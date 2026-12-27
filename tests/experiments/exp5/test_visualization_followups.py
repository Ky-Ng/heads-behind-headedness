"""Tests of the three follow-up sections of the results page of Experiment 5: path patching, attention and the
head-final patch (``visualization.follow_data``, ``page/``). No model: the sections are made from the saved files
alone, and the tests are skipped when no seed has them.

The saved files (``paths.json``, ``attention.json``, ``headfinal.json`` and their ``.npz``) are parsed here and not by
the code under test. The page holds their numbers rounded and in another order (flat lists, numbers of pairs for
rates, tags for the names of the joint sets), so every number is found again here by its saved name and compared
within the rounding. The labels of the edges, the default head and the keys of the address are made by the page's
script, which is run with node.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments.exp5.config import ADJ_INTO_VERB, RESULTS, VERB_INTO_ADJ, VISUALIZATION
from experiments.exp5.gridreport import GRIDS_FILE
from experiments.exp5.visualization import PAGE_FILE, SOURCES, page_data, page_html

PAGE = VISUALIZATION / PAGE_FILE
FILES = {"paths": "paths.json", "attention": "attention.json", "headfinal": "headfinal.json"}
N_LAYERS, N_HEADS = 4, 2
HEADS = [f"L{layer}H{head}" for layer in range(N_LAYERS) for head in range(N_HEADS)]
CARRY, PART, MIN_KEPT = 0.5, 0.2, 16
NOT_REPORTED = {43: 8, 45: 4, 46: 16}
"""Seed -> how many of its grids are not reported, as in ``test_visualization``."""

PLACES = {"the swapped word": "swap", "the positions between the swapped word and the shared verb": "between", "the shared verb": "verb", "<sep>": "sep",
          "the head-final words before the noun": "prefix", "the reading position": "read"}
"""How a joint set of the saved files names a kind of source position -> the kind."""

node_needed = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed: the script of the page cannot be run here")


@pytest.fixture(scope="module")
def saved() -> dict[int, dict[str, Any]]:
    """Seed -> the records of its three follow-up files and of its ``grids.json``, by grid name, and its folder."""
    found = {}
    for path in sorted(RESULTS.glob(f"seed*/{FILES['paths']}")):
        folder, seed = path.parent, int(path.parent.name.removeprefix("seed"))
        if not all((folder / name).is_file() for name in (*FILES.values(), GRIDS_FILE)):
            continue
        found[seed] = {kind: json.loads((folder / name).read_text())["grids"] for kind, name in FILES.items()}
        found[seed].update(grids=json.loads((folder / GRIDS_FILE).read_text())["grids"], folder=folder)
    if not found:
        pytest.skip(f"no seed has the follow-up files under {RESULTS}")
    return found


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    """The data of the page, made now from the files on disk."""
    return page_data()


def close(shown: float, value: float, decimals: int) -> bool:
    """Whether a number of the page is a saved number rounded to some decimals."""
    return abs(shown - value) <= 0.5 * 10 ** -decimals + 1e-9


def verdict(mean: float) -> str:
    return "carries" if mean >= CARRY else "partial" if mean >= PART else "none"


def numbers(rates: Any, n_kept: int) -> list[int] | None:
    """Rates of the three roles (a mapping or a list) as numbers of kept pairs."""
    if rates is None:
        return None
    values = [rates[role] for role in ("original", "counterfactual", "other")] if isinstance(rates, dict) else list(rates)
    return [round(value * n_kept) for value in values]


def receiver(name: str) -> tuple[str, int, int, int] | None:
    """``"K of L2H1@5 (query 8)"`` -> ``("k", head index, position, query)``; ``"MLP3@8"`` -> ``("mlp", layer, position, position)``."""
    head = re.fullmatch(r"([QKV]) of L(\d)H(\d)@(\d+)(?: \(query (\d+)\))?", name)
    if head:
        position = int(head[4])
        return head[1].lower(), N_HEADS * int(head[2]) + int(head[3]), position, position if head[5] is None else int(head[5])
    mlp = re.fullmatch(r"MLP(\d)@(\d+)", name)
    return ("mlp", int(mlp[1]), int(mlp[2]), int(mlp[2])) if mlp else None


def flat_index(positions: list[int], kind: str, unit: int, position: int) -> int:
    """Where the page holds a single patch: per head its Q, its K at every source, its V at every source; then the MLP inputs."""
    n_sources = len(positions)
    if kind == "mlp":
        return N_LAYERS * N_HEADS * (1 + 2 * n_sources) + unit
    return unit * (1 + 2 * n_sources) + (0 if kind == "q" else 1 + positions.index(position) + (n_sources if kind == "v" else 0))


def tag_of(name: str) -> list[Any]:
    """The tag the page should hold for a joint set of the saved files, from its saved name."""
    kinds = {"K": "k", "V": "v", "K and V": "kv"}
    if found := re.fullmatch(r"L(\d): (K and V|K|V) of both heads at (.+)", name):
        return ["L", int(found[1]), kinds[found[2]], PLACES[found[3]]]
    if found := re.fullmatch(r"L(\d)H(\d): Q, and K and V at every source position", name):
        return ["H", int(found[1]), int(found[2])]
    fixed = {"All layers: K and V of all heads from the swapped word to the shared verb": ["HI"], "All layers: Q of all heads at the reading position": ["Q"],
             "All layers: Q of all heads and every MLP input at the reading position": ["QM"], "Everything together": ["E"]}
    if name in fixed:
        return fixed[name]
    found = re.fullmatch(r"All layers: K and V of all heads at (.+)", name)
    return ["A", PLACES[found[1]]]


def explorations(rec: dict[str, Any], shown: dict[str, Any]) -> list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]]:
    """(key, the saved exploration, the page's) for P-M2 and P-M1 of one grid."""
    return [("m2", rec["m2"], shown["m2"]), ("m1", rec["m1"]["exploration"], shown["m1"]["ex"])]


def functions(script: str, *names: str) -> str:
    """The sources of some top-level functions and one-line constants of the page's script."""
    parts = []
    for name in names:
        found = re.search(rf"  function {name}\(.*?\n  \}}\n", script, re.S) or re.search(rf"  const {name} = .*\n", script)
        assert found, name
        parts.append(found.group(0))
    return "".join(parts)


def run_node(tmp_path: Path, source: str, payload: Any) -> Any:
    program = tmp_path / "program.js"
    program.write_text(source)
    return json.loads(subprocess.run(["node", str(program)], input=json.dumps(payload), capture_output=True, text=True, check=True).stdout)


# ----------------------------------------------------------------------------------------------------------------------
# path patching
# ----------------------------------------------------------------------------------------------------------------------

def test_every_patch_of_the_path_patching_is_on_the_page(saved, data):
    singles = joints = edges = further = 0
    for seed, files in saved.items():
        shown_seed = data["seeds"][str(seed)]["paths"]
        assert sorted(shown_seed) == sorted(files["paths"])
        for name, rec in files["paths"].items():
            shown, n_kept = shown_seed[name], rec["n_kept"]
            assert (shown["reported"], shown["n_kept"], shown["kept_text"], shown["full"]) == (rec["reported"], n_kept, rec["kept_text"], rec["full"])
            assert shown["aligned"] == rec["layout"]["aligned"] and shown["m1"]["reported"] == rec["m1"]["reported"]
            for key, ex, page in explorations(rec, shown):
                assert (ex is None) == (page is None), (seed, name, key)
                if ex is None:
                    continue
                where = (seed, name, key)
                positions = [source["position"] for source in ex["sources"]]
                assert page["src"] == [[source["position"], source["position_counterfactual"], source["kind"]] for source in ex["sources"]]
                assert (page["scored"], page["scored_cf"], page["full"]) == (ex["scored"], ex["scored_counterfactual"], ex["full"])
                for side, run in (("o", "original"), ("c", "counterfactual")):
                    assert close(page["un"][side][0], ex["unpatched"][run]["mean"], 3) and close(page["un"][side][1], ex["unpatched"][run]["std"], 3)
                seen, best = set(), None
                for node in ex["nodes"]:
                    if node["depth"] > 0:
                        continue
                    kind, unit, position, query = receiver(node["name"])
                    assert query == ex["scored"] and (kind in "kv" or position == query), (where, node["name"])
                    index = flat_index(positions, kind, unit, position)
                    seen.add(index)
                    assert close(page["mean"][index], node["mean"], 4) and close(page["std"][index], node["std"], 4), (where, node["name"])
                    assert verdict(page["mean"][index]) == node["verdict"], (where, node["name"])  # the page computes the verdict from its rounded mean
                    assert (page["top"][index] if page["top"] else None) == numbers(node["rates"], n_kept), (where, node["name"])
                    if kind == "k":
                        score, at = page["score"][unit * len(positions) + positions.index(position)], unit * len(positions) + positions.index(position)
                        assert close(score[0], node["score"]["original"], 3) and close(score[1], node["score"]["node"], 3), (where, node["name"])
                        senders = node["score"]["senders"]
                        assert (senders is None) == (page["parts"] is None or page["parts"][at] is None), (where, node["name"])
                        if senders is not None:
                            assert len(page["parts"][at]) == len(senders) and all(close(part, one["mean"], 4) for part, one in zip(page["parts"][at], senders))
                    if kind != "mlp" and (best is None or node["mean"] > best[1]):
                        best = (index, node["mean"])
                    patched = page["edges"].get(str(index))
                    assert (patched is None) == (not node["edges"]), (where, node["name"])
                    for one, edge in zip(patched or [], node["edges"] or []):
                        assert one[0] == edge["sender"] and close(one[1], edge["mean"], 4) and close(one[2], edge["std"], 4) and one[4] == numbers(edge["rates"], n_kept)
                        edges += 1
                    singles += 1
                assert seen == set(range(len(page["mean"]))) and len(page["mean"]) == N_HEADS * N_LAYERS * (1 + 2 * len(positions)) + N_LAYERS, where
                assert page["mean"][page["best"]] == page["mean"][best[0]], where  # the default: the largest single Q, K or V patch
                assert len(page["joints"]) == len(ex["joints"])
                for one, joint in zip(page["joints"], ex["joints"]):
                    assert one["tag"] == tag_of(joint["name"]) and one["n"] == len(joint["receivers"]), (where, joint["name"])
                    assert close(one["mean"], joint["mean"], 4) and close(one["std"], joint["std"], 4) and verdict(one["mean"]) == joint["verdict"], (where, joint["name"])
                    assert one["top"] == numbers(joint["rates"], n_kept)
                    joints += 1
                layered = [joint["mean"] for joint in ex["joints"] if tag_of(joint["name"])[0] == "L"]
                assert (page["best_joint"] is None) == (not layered)
                if layered:
                    assert page["joints"][page["best_joint"]]["tag"][0] == "L" and close(page["joints"][page["best_joint"]]["mean"], max(layered), 4)
                deeper = [node for node in ex["nodes"] if node["depth"] > 0]
                assert len(page["more"]) == len(deeper)
                for one, node in zip(page["more"], deeper):
                    kind, unit, position, query = receiver(node["name"])
                    assert (one["kind"], one["pos"], one["query"], one["depth"]) == (kind, position, query, node["depth"])
                    assert (kind == "mlp" and one["layer"] == unit) or N_HEADS * one["layer"] + one["head"] == unit
                    assert close(one["mean"], node["mean"], 4) and one["via"] == [node["reached_from"]["sender"], node["reached_from"]["receiver"]]
                    further += 1
    assert singles > 1000 and joints > 1000 and edges > 0 and further > 0


def test_the_raw_measurement_after_a_patch_is_computed_from_every_pair(saved, data):
    """Raw after a patch = mean over the kept pairs of normalized x (counterfactual - original) + original, from the ``.npz``.
    The same arrays give the saved normalized mean again, so the arrays are the ones the saved means were made from."""
    checked = 0
    first = min(saved)
    for seed, files in saved.items():
        names = list(files["paths"]) if seed == first else list(files["paths"])[::11]
        for name in names:
            rec, shown = files["paths"][name], data["seeds"][str(seed)]["paths"][name]
            if not rec["reported"]:
                continue
            with np.load(files["folder"] / rec["arrays"]) as arrays:
                keep = arrays["keep"]
                assert int(keep.sum()) == rec["n_kept"]
                for key, ex, page in explorations(rec, shown):
                    if ex is None:
                        continue
                    low, high = arrays[f"{key}_original"][keep].astype(np.float64), arrays[f"{key}_counterfactual"][keep].astype(np.float64)
                    assert close(page["un"]["o"][0], low.mean(), 3) and close(page["un"]["c"][0], high.mean(), 3), (seed, name, key)
                    positions = [source["position"] for source in ex["sources"]]
                    by_name = {node["name"]: node for node in ex["nodes"]}
                    normalized = arrays[f"{key}_nodes"][keep].astype(np.float64)
                    for column, node_name in enumerate(str(one) for one in arrays[f"{key}_node_names"]):
                        node = by_name[node_name]
                        assert abs(normalized[:, column].mean() - node["mean"]) < 1e-5, (seed, name, key, node_name)  # reproduces the saved normalized mean
                        if node["depth"] > 0:
                            continue
                        kind, unit, position, _ = receiver(node_name)
                        raw = (normalized[:, column] * (high - low) + low).mean()
                        assert close(page["raw"][flat_index(positions, kind, unit, position)], raw, 3), (seed, name, key, node_name)
                        checked += 1
                    joint_values = arrays[f"{key}_joints"][keep].astype(np.float64)
                    joint_names = [str(one) for one in arrays[f"{key}_joint_names"]]
                    assert joint_names == [joint["name"] for joint in ex["joints"]]
                    for column, (one, joint) in enumerate(zip(page["joints"], ex["joints"])):
                        assert abs(joint_values[:, column].mean() - joint["mean"]) < 1e-5
                        assert close(one["raw"], (joint_values[:, column] * (high - low) + low).mean(), 3), (seed, name, key, joint["name"])
    assert checked > 5000


SAMPLE = ((42, f"C1_bare_{ADJ_INTO_VERB}_offset0"), (42, f"C1_bare_{VERB_INTO_ADJ}_offset0"), (42, f"C4_det_{ADJ_INTO_VERB}_offset0"),
          (43, f"C3-trained_bare_{ADJ_INTO_VERB}_offset0"), (44, f"C1_bare_{ADJ_INTO_VERB}_offset0"), (42, f"C5_det_{VERB_INTO_ADJ}_offset50"))
"""Grids whose edges are written by the page's script here: both directions, sentences of different lengths, an offset."""


@node_needed
def test_the_edges_are_written_as_the_researcher_writes_them(saved, data, tmp_path):
    """<token(position).input, query token(position).z>, with pair 0's tokens: the original's at its positions, the
    counterfactual's at the aligned positions."""
    script = (SOURCES / "page.js").read_text()
    cases, expected = [], []
    for seed, name in SAMPLE:
        if seed not in saved:
            continue
        rec, grid, shown = saved[seed]["paths"][name], saved[seed]["grids"][name], data["seeds"][str(seed)]["paths"][name]
        original, counterfactual = grid["pair0"]["original"]["tokens"], grid["pair0"]["counterfactual"]["tokens"]
        for key, ex, page in explorations(rec, shown):
            if ex is None:
                continue
            positions = [source["position"] for source in ex["sources"]]
            asks = []
            for node in ex["nodes"]:
                kind, unit, position, query = receiver(node["name"])
                if node["depth"] > 0 or kind == "mlp":
                    continue
                asks.append(flat_index(positions, kind, unit, position))
                at_cf, query_cf = node["position_counterfactual"], ex["scored_counterfactual"]
                expected.append({"at": [unit, kind, -1 if kind == "q" else positions.index(position)],
                                 "original": f"<{original[position]}({position}).{kind}, {original[query]}({query}).z>",
                                 "counterfactual": f"<{counterfactual[at_cf]}({at_cf}).{kind}, {counterfactual[query_cf]}({query_cf}).z>"})
            cases.append({"g": {"pair0": data["seeds"][str(seed)]["grids"][name]["pair0"]}, "ex": {key: page[key] for key in ("src", "scored", "scored_cf")}, "asks": asks})
    source = (f"const NL = {N_LAYERS}, NH = {N_HEADS};\n" + functions(script, "nodeIndex", "nodeAt", "edgeLabels")
              + "const cases = JSON.parse(require('fs').readFileSync(0, 'utf8')), out = [];\n"
              "for (const one of cases) for (const index of one.asks) { const at = nodeAt(one.ex, index); "
              "out.push({ at: [at.hd, at.kind, at.s], back: nodeIndex(one.ex, at.hd, at.kind, at.s) === index, ...edgeLabels(one.g, one.ex, at.kind, at.s) }); }\n"
              "console.log(JSON.stringify(out));\n")
    out = run_node(tmp_path, source, cases)
    assert len(out) == len(expected) > 400
    for got, want in zip(out, expected):
        assert got.pop("back") and got == want
    written = {(one["original"], one["counterfactual"]) for one in out}
    if 42 in saved:  # the examples of the design, with pair 0's words
        assert ("<kicks(3).k, dog(8).z>", "<zany(3).k, dog(9).z>") in written and ("<dog(8).q, dog(8).z>", "<dog(9).q, dog(9).z>") in written
        assert ("<kicks(3).v, touches(5).z>", "<zany(3).v, touches(5).z>") in written  # scored with M1: the query is the shared verb
        assert ("<zany(3).k, dog(9).z>", "<kicks(3).k, dog(8).z>") in written  # verb_into_adj: the adjective sentence is the original


@node_needed
def test_the_picture_opens_on_the_head_with_the_largest_single_patch(saved, data, tmp_path):
    script = (SOURCES / "page.js").read_text()
    cases, expected = [], []
    for seed, name in SAMPLE:
        if seed not in saved:
            continue
        rec, shown = saved[seed]["paths"][name], data["seeds"][str(seed)]["paths"][name]
        for key, ex, page in explorations(rec, shown):
            if ex is None:
                continue
            positions = [source["position"] for source in ex["sources"]]
            heads = [(node["mean"], receiver(node["name"])) for node in ex["nodes"] if node["depth"] == 0 and node["kind"] != "mlp"]
            top = max(heads, key=lambda one: one[0])[1]
            in_head = max(one[0] for one in heads if one[1][1] == 1)  # the largest input of L0H1, when that head is chosen (its tiny values tie on the page)
            cases.append({key: page[key] for key in ("src", "mean", "best")})
            expected.append(([top[1], top[0], -1 if top[0] == "q" else positions.index(top[2])], in_head))
    source = (f"const NL = {N_LAYERS}, NH = {N_HEADS}, HEADS = {json.dumps(HEADS)}; let state = {{}};\n" + functions(script, "nodeIndex", "nodeAt", "routeOf", "ppOne")
              + "const cases = JSON.parse(require('fs').readFileSync(0, 'utf8')), out = [];\n"
              "for (const ex of cases) { const row = []; for (const head of [null, 'L0H1']) { state = { head, route: null }; const sel = ppOne(ex); "
              "row.push([sel.hd, sel.kind, sel.s, ex.mean[sel.index]]); if (sel.auto !== (head === null) || sel.index !== nodeIndex(ex, sel.hd, sel.kind, sel.s)) throw new Error('auto'); } out.push(row); }\n"
              "console.log(JSON.stringify(out));\n")
    out = run_node(tmp_path, source, cases)
    assert len(out) == len(expected) >= 6
    for (opened, chosen), (top, in_head) in zip(out, expected):
        assert opened[:3] == top and chosen[0] == 1 and close(chosen[3], in_head, 4)
    if 44 in saved:  # seed 44, C1: the key of Layer 3 head 0 at the swapped word is the largest single patch
        rec = saved[44]["paths"][f"C1_bare_{ADJ_INTO_VERB}_offset0"]
        largest = max((node for node in rec["m2"]["nodes"] if node["depth"] == 0 and node["kind"] != "mlp"), key=lambda node: node["mean"])
        shown = data["seeds"]["44"]["paths"][rec["name"]]["m2"]
        assert shown["best"] == flat_index([source[0] for source in shown["src"]], *receiver(largest["name"])[:3])


@node_needed
def test_the_follow_up_keys_of_the_address_leave_an_old_address_as_it_was(tmp_path):
    script = (SOURCES / "page.js").read_text()
    runs = ["original", "counterfactual", "verb_layer0", "verb_layer1", "swap_layer2"]
    stubs = (f"const DATA = {{ default_run: 'verb_layer1', attention_runs: {json.dumps([{'key': key} for key in runs])} }};\n"
             f"const HEADS = {json.dumps(HEADS)}, NL = {N_LAYERS}; let opensAt = null; let location = {{ hash: '' }}; let state = {{}};\n"
             "const missing = (value) => value === null || value === undefined;\n")
    asked = {
        "#contrast=C2&seed=43&site=Layer%201&position=5": [{}, None, []],
        "#findings": [{}, None, []],
        "#contrast=C1&score=M1&pp=both&layer=2&route=KV5": [{"score": "m1", "pp": "both", "layer": 2, "route": "kv5"}, "paths", ["score=m1", "pp=both", "layer=2", "route=kv5"]],
        "#head=l3h0&route=k3": [{"head": "L3H0", "route": "k3"}, "paths", ["head=L3H0", "route=k3"]],
        "#run=swap_layer2": [{"run": "swap_layer2"}, "attention", ["run=swap_layer2"]],
        "#run=verb_layer1&head=L9H9&route=x3&pp=neither": [{}, "paths", []],
    }
    source = (stubs + functions(script, "FOLLOW_KEYS", "SCORES", "followDefaults", "followFromHash", "followParts")
              + f"const out = {{}};\nfor (const hash of {json.dumps(list(asked))}) {{ location = {{ hash }}; opensAt = null; const base = followDefaults(); state = followFromHash(); "
              "const changed = {}; for (const key of Object.keys(base)) if (state[key] !== base[key]) changed[key] = state[key]; out[hash] = [changed, opensAt, followParts()]; }\n"
              "console.log(JSON.stringify(out));\n")
    assert run_node(tmp_path, source, None) == asked
    assert "followParts()" in functions(script, "hashText") and "followFromHash" not in functions(script, "fromHash")  # the explorer's own keys are read as before


# ----------------------------------------------------------------------------------------------------------------------
# attention
# ----------------------------------------------------------------------------------------------------------------------

def test_the_attention_weights_on_the_page_are_the_saved_ones(saved, data):
    cells = 0
    assert [run["key"] for run in data["attention_runs"]] == ["original", "counterfactual"] + [f"{word}_layer{layer}" for word in ("verb", "swap") for layer in range(3)]
    assert data["default_run"] == "verb_layer1" and data["heads"] == HEADS
    for seed, files in saved.items():
        shown_seed = data["seeds"][str(seed)]["attention"]
        assert sorted(shown_seed) == sorted(files["attention"])
        for name, rec in files["attention"].items():
            shown = shown_seed[name]
            assert (shown["reported"], shown["n_kept"], shown["kept_text"]) == (rec["reported"], rec["n_kept"], rec["kept_text"])
            if not rec["reported"]:
                continue
            assert rec["heads"] == HEADS and [run["key"] for run in shown["runs"]] == [run["key"] for run in rec["runs"]] == [run["key"] for run in data["attention_runs"]]
            original = rec["at_m2"]["original"]
            for run, held in zip(rec["runs"], shown["runs"]):
                table = rec["at_m2"][run["key"]]
                first = 0 if run["patch"] is None else int(run["patch"]["site"].removeprefix("Layer ")) + 1
                assert held["layers"] == list(range(first, N_LAYERS)) and held["query"] == run["query"] == table["query"]
                for head in range(N_LAYERS * N_HEADS):
                    if head < N_HEADS * first:  # not on the page: the page shows the original run's row, which is what the saved file holds
                        assert np.allclose(table["mean"][head], original["mean"][head], atol=1e-6) and np.allclose(table["std"][head], original["std"][head], atol=1e-6), (seed, name, run["key"], head)
                        continue
                    row = head - N_HEADS * first
                    assert len(held["mean"][row]) == len(table["mean"][head]) == run["query"] + 1
                    assert all(close(a, b, 4) for a, b in zip(held["mean"][row], table["mean"][head])) and all(close(a, b, 3) for a, b in zip(held["std"][row], table["std"][head]))
                    cells += len(table["mean"][head])
                m2 = rec["m2"]["runs"].get(run["key"])
                assert (held["m2"] is None) == (m2 is None) == (run["patch"] is None)
                if m2:
                    assert close(held["m2"][0], m2["mean"], 4) and close(held["m2"][1], m2["std"], 4) and verdict(held["m2"][0]) == m2["verdict"]
                    assert held["m2"][2] == numbers(m2["role_rates"], rec["n_kept"])
            for key in ("original", "counterfactual"):
                table, held = rec["at_shared_verb"][key], shown["verb"][key]
                assert len(held["mean"]) == N_LAYERS * N_HEADS
                for head in range(N_LAYERS * N_HEADS):
                    assert all(close(a, b, 4) for a, b in zip(held["mean"][head], table["mean"][head])) and len(held["mean"][head]) == len(table["mean"][head])
    assert cells > 100000


# ----------------------------------------------------------------------------------------------------------------------
# the head-final patch
# ----------------------------------------------------------------------------------------------------------------------

def test_the_head_final_patch_on_the_page_is_the_saved_one_and_its_fixed_cells_are_fixed(saved, data):
    cells = 0
    for seed, files in saved.items():
        shown_seed = data["seeds"][str(seed)]["headfinal"]
        assert sorted(shown_seed) == sorted(files["headfinal"])
        for name, rec in files["headfinal"].items():
            shown = shown_seed[name]
            assert (shown["reported"], shown["n_kept"], shown["kept_text"]) == (rec["reported"], rec["n_kept"], rec["kept_text"])
            assert shown["columns"] == [{key: column[key] for key in ("name", "position", "position_counterfactual", "token", "token_counterfactual")} for column in rec["columns"]]
            tokens = files["grids"][name]["pair0"]
            for column in rec["columns"]:  # the tokens under the columns are pair 0's
                assert column["token"] == tokens["original"]["tokens"][column["position"]] and column["token_counterfactual"] == tokens["counterfactual"]["tokens"][column["position_counterfactual"]]
            if not rec["reported"]:
                continue
            assert rec["site_labels"] == data["site_labels"] and rec["columns"][-1]["position"] == files["grids"][name]["layout"]["read"]
            with np.load(files["folder"] / rec["arrays"]) as arrays:
                keep = arrays["keep"]
                raw = arrays["ld"][keep].astype(np.float64).mean(0)
                low, high = arrays["ld_original"][keep].astype(np.float64), arrays["ld_counterfactual"][keep].astype(np.float64)
                again = arrays["m2"][keep].astype(np.float64) * (high - low)[:, None, None] + low[:, None, None]  # the formula of the path patching's raw column, where both are saved
                assert np.allclose(again, arrays["ld"][keep], atol=2e-3), (seed, name)
            last = len(rec["site_labels"]) - 1
            for site in range(last + 1):
                for cell, column in enumerate(rec["columns"]):
                    mean = rec["m2"]["mean"][site][cell]
                    assert close(shown["mean"][site][cell], mean, 4) and close(shown["std"][site][cell], rec["m2"]["std"][site][cell], 4), (seed, name, site, cell)
                    assert verdict(shown["mean"][site][cell]) == rec["m2"]["verdict"][site][cell] and close(shown["raw"][site][cell], raw[site, cell], 3)
                    assert shown["top"][site][cell] == numbers([rec["roles"]["after"][role][site][cell] for role in range(3)], rec["n_kept"])
                    # what the page calls "by construction"
                    if site == last:
                        assert abs(mean - (1.0 if cell == len(rec["columns"]) - 1 else 0.0)) < 1e-4, (seed, name, site, cell, mean)
                    if site == 0 and column["position"] == column["position_counterfactual"]:
                        assert abs(mean) < 1e-4, (seed, name, cell, mean)
                    cells += 1
    assert cells > 5000


# ----------------------------------------------------------------------------------------------------------------------
# grids that are not reported, folders without the follow-up files, and the page itself
# ----------------------------------------------------------------------------------------------------------------------

def test_a_grid_that_is_not_reported_has_its_kept_count_and_no_number(saved, data):
    for seed, count in NOT_REPORTED.items():
        if seed not in saved:
            continue
        blank = [name for name, rec in saved[seed]["grids"].items() if rec["n_kept"] < MIN_KEPT]
        assert len(blank) == count
        for name in blank:
            kept = f"{saved[seed]['grids'][name]['n_kept']} of {saved[seed]['grids'][name]['n_pairs']} pairs translated"
            paths, attention, headfinal = (data["seeds"][str(seed)][kind][name] for kind in ("paths", "attention", "headfinal"))
            assert not paths["reported"] and paths["m2"] is None and paths["m1"]["ex"] is None and paths["kept_text"] == kept
            assert not attention["reported"] and attention["runs"] is None and attention["verb"] is None and attention["kept_text"] == kept
            assert not headfinal["reported"] and headfinal["mean"] is None and headfinal["raw"] is None and headfinal["kept_text"] == kept
    for seed, files in saved.items():  # P-M1 exists exactly where the grid reports M1
        for name, rec in files["paths"].items():
            shown = data["seeds"][str(seed)]["paths"][name]["m1"]
            assert (shown["ex"] is not None) == (rec["reported"] and files["grids"][name]["m1"]["reported"]), (seed, name)
            assert shown["reported"] == files["grids"][name]["m1"]["reported"] and (shown["why"] is None) == shown["reported"]


def test_a_seed_without_the_follow_up_files_still_makes_a_page(tmp_path, saved):
    seed = min(saved)
    folder = tmp_path / "results" / f"seed{seed}"
    folder.mkdir(parents=True)
    shutil.copy(saved[seed]["folder"] / GRIDS_FILE, folder / GRIDS_FILE)
    made = page_data(tmp_path / "results")
    assert (made["seeds"][str(seed)]["paths"], made["seeds"][str(seed)]["attention"], made["seeds"][str(seed)]["headfinal"]) == ({}, {}, {})
    assert 'id="paths-body"' in page_html(made)


def test_each_follow_up_section_states_the_status_of_its_design_and_the_page_explains_its_terms():
    template, script = (SOURCES / "template.html").read_text(), (SOURCES / "page.js").read_text()
    order = ("top", "explorer", "summary", "across", "paths", "attention", "headfinal", "findings", "redefined", "howto", "table")
    places = [template.index(f'id="{section}"') for section in order]
    assert places == sorted(places)
    for section, following in (("paths", "attention"), ("attention", "headfinal"), ("headfinal", "findings")):
        body = template[template.index(f'<section id="{section}">'):template.index(f'<section id="{following}">')]
        assert f'<a href="#{section}">' in template
        heading, pilot = body.index("</h2>"), body.index('<p class="pilot"><b>Design confirmed on 2026-12-23, after the runs.</b>')
        assert heading < pilot < body.index("<p>") and "Each number is one checkpoint; the seeds differ." in body  # the first thing under the heading
        assert all(f'id="{section}-{part}"' in body for part in ("context", "body", "across"))
    howto = template[template.index('<section id="howto">'):template.index('<section id="table">')]
    for phrase in ("mean over the kept pairs", "translates correctly in both sentences", "at most <!--exp5:n_pairs-->", "standard deviation over those pairs",
                   "divided by the square root of the number of kept pairs", "within two standard errors of <!--exp5:partial--> or <!--exp5:carries-->",
                   "A[query, j]", "softmax over j of q[query] · k[j]", "z[query] = sum over j of A[query, j] v[j]", "&lt;kicks(3).k, dog(8).z&gt;", "&lt;zany(3).k, dog(9).z&gt;"):
        assert phrase in howto, phrase
    # the words of the table of edges and of the picture
    for phrase in ("Edge in the counterfactual prompt", "Edge in the original prompt", "Logit difference measured", "Raw, original unpatched", "Raw, after the patch",
                   "Raw, counterfactual unpatched", "Top prediction after the patch", "The parts do not add up to the change", "a sender swap", "is not tested.", "1 by construction", ", read here"):
        assert phrase in script, phrase
    style = (SOURCES / "style.css").read_text()
    for name in ("--route-v", "--route-k", "--route-q"):
        assert style.count(name + ":") == 3  # one per theme block
    if PAGE.is_file():
        page = PAGE.read_text()
        assert page.count("Design confirmed on 2026-12-23, after the runs.") == 3 and "edge patch" not in page and "<!--exp5:" not in page
