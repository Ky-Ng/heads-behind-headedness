"""The results page of Experiment 5, ``results/visualization/index.html``: its data and its text, from the saved files.

The page is one file that opens from disk with no server and loads nothing from the network. Its first screen is a
picture of one patch: the original run, the counterfactual run at its own positions, and the intervened run under a
lattice of sites by patched positions in which every cell is coloured by a measurement and shows its mean. The rest
of the page (what the selected grid shows, the same grid across seeds, the findings across the seeds, why M2 was
redefined, how to read the page, a table view) follows the pickers, and so do the three sections of the follow-up
experiments (path patching, attention, the head-final patch).

Nothing here runs the model. The page is made from

- ``results/seed<N>/grids.json`` of every seed that has one (``gridreport.record`` lists the keys of a record); the
  page offers exactly those seeds, and its data holds every record as it is in the file;
- ``results/seed<N>/prefix_check.json`` where it exists (``run_prefix_check.py``, an extra check outside the confirmed
  design) and ``results/limit_split.json`` where it exists (``run_limit_split.py``, another extra check);
- the per-pair arrays ``results/seed<N>/<grid>.npz`` of the ``verb_into_adj`` grids at offset 0, for one count that
  ``grids.json`` does not hold: the part of speech of every top prediction that is another word (:func:`other_kinds`);
- the three follow-up experiments of a seed where their files exist: ``paths.json``, ``attention.json`` and
  ``headfinal.json`` with the per-pair arrays beside them (:func:`follow_data`). Their design was confirmed on 2026-12-23, after the runs, and each of their sections on the page says so. The page holds their numbers rounded
  (:func:`compact`), and the mean raw measurement after each patch, which the ``.json`` files do not hold, is computed
  from the per-pair arrays (:func:`raw_means`);
- the hand-written sources in ``page/``: ``template.html`` (the page's fixed text), ``style.css`` and ``page.js`` (which
  draws the pickers, the patching picture, the grids and the tables from the data).

:func:`page_data` is everything the script of the page reads. :func:`grid_summary` is the text of the section "What
this grid shows" for one grid, and :func:`findings` the text of the section "Findings across the seeds"; every number
of either is computed here from that data. :func:`page_html` puts the data and the text into the template.
``run_visualization.py`` is the command.

Import-only.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.exp5.config import (
    ADJ_INTO_VERB, BARE, CARRIES, CONTRAST_NAMES, DET, DIRECTIONS, FOLDER, HELD_OUT_CONTRASTS, MAIN_OFFSET, MIN_KEPT, N_PAIRS, OFFSETS, OTHER_MAX_WORDS,
    OTHER_MIN_SHARE, OTHER_TAGS, PARTIAL, RESULTS, ROLES, SITE_LABELS, STEP, TRAINED_CONTRASTS, VARIANTS, VERB_INTO_ADJ, VISUALIZATION,
)
from experiments.exp5.attention import PATCHES, RECORDS_FILE as ATTENTION_FILE, UNPATCHED_RUNS
from experiments.exp5.closurepaths import EVERYTHING, HEAD_INITIAL_JOINT, PLACE_WORDS, Q_JOINT, QUERY_JOINT, all_joint, head_joint, layer_joint
from experiments.exp5.contrasts import contrast
from experiments.exp5.gridreport import GRIDS_FILE, SENTENCE_NAMES, Record, order, read_grids
from experiments.exp5.headfinal import RECORDS_FILE as HEADFINAL_FILE
from experiments.exp5.pathsreport import PATHS_FILE, read_paths
from grammar import lexicon
from grammar.unused_words import UNUSED_WORDS

PAGE_FILE: str = "index.html"
"""Name of the page in ``config.VISUALIZATION``."""

PREFIX_FILE: str = "prefix_check.json"
"""Name of the file of the extra check in a seed's folder (``run_prefix_check.JSON_FILE``)."""

SPLIT_FILE: str = "limit_split.json"
"""Name of the file of the split of M2 in ``verb_into_adj``, in the results folder (``run_limit_split.JSON_FILE``)."""

SOURCES: Path = FOLDER / "page"
"""The hand-written sources of the page: ``template.html``, ``style.css``, ``page.js``."""

DEFAULT_SITE: str = "Layer 1"
"""Site of the cell that is selected when the page opens; its position is the shared verb."""

DEFAULT_DIRECTION: str = ADJ_INTO_VERB
"""Direction of the grid that is shown when the page opens: the one in which both verbs are in the original."""

CONTRAST_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (("C1 to C5", HELD_OUT_CONTRASTS), ("Trained versions", TRAINED_CONTRASTS))
"""The two groups of tiles of the contrast picker."""

VARIANT_GLOSS: Mapping[str, str] = {BARE: "no determiners", DET: "a determiner on every noun outside the swapped clause"}
"""Variant -> what it is."""

MEASUREMENTS: tuple[tuple[str, str, str], ...] = (
    ("m2", "M2", "which verb follows the relative clause's noun (primary)"),
    ("m1", "M1", "the class of the next head-initial word"),
    ("m0", "M0", "the control: noun against adjective"),
)
"""The measurements that can colour the picture: key in a record, name, and one line on what each is."""

TAG_TEXT: Mapping[str, str] = {"relativizer": "a relativizer of the original", "noun": "the relative clause's noun", "adjective": "the adjective",
                               "other_verb": "another verb of the original", "absent": "a word absent from the original",
                               "no_role": "another word of the original"}
"""Kind of another word (``config.OTHER_TAGS``) -> how the page names it."""

LAYERS: tuple[int, ...] = (1, 2, 3)
"""Indices in ``config.SITE_LABELS`` of the sites after layer 0, layer 1 and layer 2: the sites at which a patch at the
shared verb can still reach the head-final side. A grid *carries at the shared verb* when M2 carries at one of them."""

NEAR_ERRORS: float = 2.0
"""A mean is *on a cut-off* when it is within this many standard errors of it. The standard error is the saved
standard deviation over the kept pairs divided by the square root of their number."""

M0_NEAR_ONE: float = 0.95
"""The control M0 at the swapped word at the embedding is called low below this."""

M0_QUIET: float = 0.02
"""The control M0 at the shared verb is called moved above this absolute mean."""

BETWEEN_MOVED: float = 0.1
"""A cell between the swapped word and the shared verb is counted as moved from this absolute mean of M2."""

NAMED_ABOVE: float = 0.5
"""A named other word is listed in the findings when it is the top prediction of more than this share of the kept pairs."""

JOINT_LOW: float = 0.9
"""A joint patch of the swapped word and the shared verb is called low below this M2."""

KINDS: tuple[str, ...] = ("verb, singular form", "verb, plural form", "adjective", "adverb", "relativizer", "noun", "determiner",
                          "in no sentence of the data", "other")
"""The parts of speech :func:`part_of_speech` gives, in the order of the columns of the findings' table."""

COUNT_WORDS: Mapping[int, str] = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
"""A small count in words, for a heading and a sentence of the page."""

N_LAYERS: int = 4
"""Layers of the model. The follow-up experiments' records list the heads as ``L0H0`` to ``L3H1``."""

N_HEADS: int = 2
"""Heads per layer of the model."""

FOLLOW_DECIMALS: int = 4
"""Decimals the page keeps of a normalized measurement, an attention weight or a part of a score of the follow-up
experiments (:func:`compact`). The saved files are not rounded; the page holds 480 grids of each experiment."""

RAW_DECIMALS: int = 3
"""Decimals the page keeps of a raw logit difference or an attention score of the follow-up experiments."""

STD_DECIMALS: int = 3
"""Decimals the page keeps of the standard deviation of an attention weight."""

DEFAULT_RUN: str = "verb_layer1"
"""The intervened run of the attention tables that the page opens on: the shared verb patched after Layer 1."""

MARKER = re.compile(r"<!--exp5:(\w+)-->")
"""A place of the template that :func:`page_html` fills."""

Finding = dict[str, Any]
"""One finding: ``id``, ``title``, ``body`` (a list; a text is a paragraph, or a list item when it starts with ``"- "``;
a mapping ``{"head", "rows"}`` is a table) and ``shows`` (``{"label", "state"}``: states of the explorer that show it)."""


# ----------------------------------------------------------------------------------------------------------------------
# the data of the page
# ----------------------------------------------------------------------------------------------------------------------

def seeds_on_disk(results: Path = RESULTS) -> tuple[int, ...]:
    """The seeds that have a ``grids.json``, in ascending order: the seeds the page offers.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     for name in ("seed46/grids.json", "seed42/grids.json", "seed43/summary.md", "visualization/index.html"):
    ...         (Path(tmp) / name).parent.mkdir(exist_ok=True)
    ...         _ = (Path(tmp) / name).write_text("{}")
    ...     seeds_on_disk(Path(tmp))
    (42, 46)
    """
    found = (re.fullmatch(r"seed(\d+)", path.parent.name) for path in results.glob(f"seed*/{GRIDS_FILE}"))
    return tuple(sorted(int(match.group(1)) for match in found if match))


def blank_line(rec: Mapping[str, Any]) -> str | None:
    """The one line of a grid that is not reported; ``None`` for a reported grid.

    The page draws a grid with this line blank: no cell has a number or a colour.

    Examples
    --------
    >>> blank_line({"reported": False, "kept_text": "9 of 64 pairs translated", "min_kept": 16})
    'Not reported: 9 of 64 pairs translated, fewer than the 16 a grid needs.'
    >>> blank_line({"reported": True, "kept_text": "64 of 64 pairs translated", "min_kept": 16}) is None
    True
    """
    if rec["reported"]:
        return None
    return f"Not reported: {rec['kept_text']}, fewer than the {rec['min_kept']} a grid needs."


def grid_data(rec: Mapping[str, Any]) -> Record:
    """A grid as the page holds it: the record of ``grids.json`` unchanged, and ``blank_line``.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> from experiments.exp5.gridreport import record
    >>> rec = record(blank_grid("C1", "bare", "verb_into_adj"), 43)
    >>> data = grid_data(rec)
    >>> data["blank_line"], data["m2"] == rec["m2"], sorted(set(data) - set(rec))
    ('Not reported: 0 of 64 pairs translated, fewer than the 16 a grid needs.', True, ['blank_line'])
    """
    return {**rec, "blank_line": blank_line(rec)}


def read_json(path: Path) -> dict[str, Any] | None:
    """A JSON file, or ``None`` when it has not been written.

    Examples
    --------
    >>> read_json(Path("no/such/file.json")) is None
    True
    """
    return json.loads(path.read_text()) if path.is_file() else None


def part_of_speech() -> dict[str, str]:
    """Word -> its part of speech in the lexicon, one of :data:`KINDS` (a word of no list is ``"other"``).

    A verb has two forms, for a singular and for a plural subject. A word *in no sentence of the data* is in the
    model's vocabulary and is generated by no rule of the grammar (``grammar.unused_words``).

    Examples
    --------
    >>> kinds = part_of_speech()
    >>> kinds["chases"], kinds["chase"], kinds["which"], kinds["fears"], kinds["angry"]
    ('verb, singular form', 'verb, plural form', 'relativizer', 'in no sentence of the data', 'adjective')
    """
    kinds: dict[str, str] = {}
    for singular, plural in lexicon.NOUNS:
        kinds[singular] = kinds[plural] = "noun"
    for verbs in lexicon.VERBS.values():
        for singular, plural in verbs:
            kinds[singular], kinds[plural] = "verb, singular form", "verb, plural form"
    kinds.update({word: "adjective" for word in lexicon.ADJECTIVES})
    kinds.update({word: "adverb" for word in lexicon.ADVERBS})
    kinds.update({word: "determiner" for words in lexicon.DETERMINERS.values() for word in words})
    kinds.update({word: "relativizer" for word in lexicon.RELATIVIZERS})
    kinds.update({word: "in no sentence of the data" for word in UNUSED_WORDS})
    return kinds


def other_kinds(folder: Path, records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]] | None:
    """The parts of speech of the top predictions that are another word, after a patch at the shared verb.

    ``grids.json`` names at most three other words per cell, so the count is made here from the per-pair arrays of
    each grid (``gridreport.save_arrays``: ``keep``, ``top_after``, ``role_after``, ``roles``, ``vocab``), over the
    kept pairs of the reported ``verb_into_adj`` grids at the main offset, per site after layer 0, 1 and 2.

    Parameters
    ----------
    folder : Path
        The seed's folder, which holds every grid's ``.npz`` under the name ``rec["arrays"]``.
    records : Iterable[Mapping[str, Any]]
        The records of the seed.

    Returns
    -------
    dict[str, dict[str, Any]] or None
        site label -> ``{"n": the number of such predictions, "kinds": {part of speech: count}, "grids": the number of
        grids counted}``. ``None`` when the arrays of one of the grids are not on disk.

    Examples
    --------
    >>> other_kinds(Path("no/such/folder"), [{"direction": "verb_into_adj", "offset": 0, "reported": True, "arrays": "x.npz"}]) is None
    True
    >>> other_kinds(Path("no/such/folder"), [])
    {'Layer 0': {'n': 0, 'kinds': {}, 'grids': 0}, 'Layer 1': {'n': 0, 'kinds': {}, 'grids': 0}, 'Layer 2': {'n': 0, 'kinds': {}, 'grids': 0}}
    """
    grids = [rec for rec in records if rec["direction"] == VERB_INTO_ADJ and rec["offset"] == MAIN_OFFSET and rec["reported"]]
    if not all((folder / rec["arrays"]).is_file() for rec in grids):
        return None
    kinds, counts = part_of_speech(), {SITE_LABELS[site]: Counter() for site in LAYERS}
    for rec in grids:
        with np.load(folder / rec["arrays"]) as arrays:
            keep, column = arrays["keep"], rec["positions"].index(rec["layout"]["verb"])
            other = [str(name) for name in arrays["roles"]].index("other")
            for site in LAYERS:
                tops = arrays["top_after"][keep, site, column][arrays["role_after"][keep, site, column] == other]
                counts[SITE_LABELS[site]].update(kinds.get(str(arrays["vocab"][top]), "other") for top in tops)
    return {site: {"n": sum(count.values()), "kinds": {kind: count[kind] for kind in KINDS if count[kind]}, "grids": len(grids)}
            for site, count in counts.items()}


# ----------------------------------------------------------------------------------------------------------------------
# the follow-up experiments (attention, the head-final patch, path patching): what the page holds of each grid
# ----------------------------------------------------------------------------------------------------------------------

def compact(value: float | None, decimals: int = FOLLOW_DECIMALS, cuts: Sequence[float] = ()) -> float | int | None:
    """A number of a follow-up experiment as the page holds it: rounded, so that the page stays small.

    A whole number is written without its decimals. A mean that is below one of ``cuts`` and would round up to it keeps
    all its decimals, so that the verdict the page computes from the number is the saved one.

    Examples
    --------
    >>> compact(0.123456), compact(-0.00001), compact(1.0), compact(None), compact(15.79569, 3)
    (0.1235, 0, 1, None, 15.796)
    >>> compact(0.19999, cuts=(0.2, 0.5)), compact(0.49996, cuts=(0.2, 0.5)), compact(0.2, cuts=(0.2, 0.5))
    (0.19999, 0.49996, 0.2)
    """
    if value is None:
        return None
    value = float(value)
    rounded = round(value, decimals)
    if any(value < cut <= rounded for cut in cuts):
        return value
    return int(rounded) if rounded == int(rounded) else rounded


def measured(value: float | None) -> float | int | None:
    """A mean of a normalized measurement as the page holds it: :func:`compact`, never rounded up to a cut-off.

    Examples
    --------
    >>> measured(0.499999), measured(0.57812345)
    (0.499999, 0.5781)
    """
    return compact(value, cuts=(PARTIAL, CARRIES))


def counts(rates: Mapping[str, float | None] | Sequence[float | None] | None, n_kept: int) -> list[int] | None:
    """The rates of the three roles of the top prediction as numbers of kept pairs, in the order of ``config.ROLES``.

    A rate of the saved files is a count divided by the number of kept pairs, so the counts lose nothing.

    Examples
    --------
    >>> counts({"original": 0.75, "counterfactual": 0.25, "other": 0.0}, 64), counts([1.0, 0.0, 0.0], 17), counts(None, 64), counts([None] * 3, 5)
    ([48, 16, 0], [17, 0, 0], None, None)
    """
    if rates is None:
        return None
    values = [rates[role] for role in ROLES] if isinstance(rates, Mapping) else list(rates)
    if any(value is None for value in values):
        return None
    found = [round(value * n_kept) for value in values]
    assert sum(found) == n_kept and all(abs(count / n_kept - value) < 1e-9 for count, value in zip(found, values)), (rates, n_kept)
    return found


def raw_means(normalized: np.ndarray, original: np.ndarray, counterfactual: np.ndarray, keep: np.ndarray) -> list[float]:
    """The mean over the kept pairs of the raw measurement after each patch, from the normalized values of every pair.

    A pair's raw value after a patch is its normalized value times (its counterfactual's value - its original's value)
    plus its original's value: the normalization of section "Measurements" of the README, solved for the patched value.

    Parameters
    ----------
    normalized : np.ndarray
        ``[pair, patch]``.
    original, counterfactual : np.ndarray
        ``[pair]``, the unpatched raw values.
    keep : np.ndarray
        ``[pair]``, the mask of the kept pairs.

    Examples
    --------
    >>> raw_means(np.array([[0.0, 1.0, 0.5], [9.0, 9.0, 9.0]]), np.array([10.0, 0.0]), np.array([-10.0, 0.0]), np.array([True, False]))
    [10.0, -10.0, 0.0]
    """
    kept = normalized[keep].astype(np.float64)
    low, high = original[keep].astype(np.float64)[:, None], counterfactual[keep].astype(np.float64)[:, None]
    return [float(value) for value in (kept * (high - low) + low).mean(0)] if kept.shape[1] else []


def joint_tags() -> dict[str, list[Any]]:
    """Name of a joint set of ``closurepaths`` -> a short tag from which the page writes its name in plain words.

    ``["L", layer, kinds, place]`` is the set of one layer (``kinds``: ``"k"``, ``"v"`` or ``"kv"``; ``place``: a kind of
    source position); ``["A", place]`` every head at one kind of source position; ``["HI"]`` every head from the swapped
    word to the shared verb; ``["Q"]`` Q of every head; ``["QM"]`` Q of every head and every MLP input; ``["H", layer,
    head]`` every input of one head; ``["E"]`` everything together.

    Examples
    --------
    >>> tags = joint_tags()
    >>> tags["L2: K of both heads at the shared verb"], tags["All layers: K and V of all heads at <sep>"], tags["L3H1: Q, and K and V at every source position"]
    (['L', 2, 'k', 'verb'], ['A', 'sep'], ['H', 3, 1])
    >>> tags["Everything together"], len(tags)
    (['E'], 90)
    """
    tags: dict[str, list[Any]] = {HEAD_INITIAL_JOINT: ["HI"], Q_JOINT: ["Q"], QUERY_JOINT: ["QM"], EVERYTHING: ["E"]}
    for place in PLACE_WORDS:
        tags[all_joint(place)] = ["A", place]
        for layer in range(N_LAYERS):
            tags.update({layer_joint(layer, kinds, place): ["L", layer, kinds, place] for kinds in ("k", "v", "kv")})
    for layer in range(N_LAYERS):
        tags.update({head_joint(layer, head): ["H", layer, head] for head in range(N_HEADS)})
    return tags


def sender_names(layer: int, moved: bool, mlp: bool = False) -> list[str]:
    """The senders of a receiver of a layer, in the order of the saved files: the token embedding, the position embedding
    where the aligned position has another index (``moved``), then every head and MLP of the layers below; for an MLP
    input also the heads of its own layer.

    Examples
    --------
    >>> sender_names(1, False), sender_names(1, True), sender_names(0, False, mlp=True)
    (['emb', 'L0H0', 'L0H1', 'MLP0'], ['emb', 'pos', 'L0H0', 'L0H1', 'MLP0'], ['emb', 'L0H0', 'L0H1'])
    """
    names = ["emb", "pos"] if moved else ["emb"]
    for below in range(layer):
        names += [f"L{below}H{head}" for head in range(N_HEADS)] + [f"MLP{below}"]
    return names + ([f"L{layer}H{head}" for head in range(N_HEADS)] if mlp else [])


def edges_data(node: Mapping[str, Any], raw: Mapping[str, float], n_kept: int) -> list[list[Any]] | None:
    """The edge patches of a receiver: per sender ``[sender, mean, std, raw mean after, counts]``; ``None`` when it was not edge-patched."""
    if not node["edges"]:
        return None
    return [[edge["sender"], measured(edge["mean"]), compact(edge["std"]), compact(raw[f"{edge['sender']} -> {node['name']}"], RAW_DECIMALS), counts(edge["rates"], n_kept)]
            for edge in node["edges"]]


def exploration_data(ex: Mapping[str, Any], arrays: Mapping[str, np.ndarray], key: str, n_kept: int) -> dict[str, Any]:
    """One exploration of the path patching (``pathsreport.exploration_record``) as the page holds it.

    The initial receivers are held as flat lists in one fixed order, so that no name is repeated: per head (layer 0
    head 0 first) its Q at the query, its K at every source position, its V at every source position; then the input of
    every layer's MLP at the query. With ``S`` source positions, head ``h`` (``2 * layer + head``) has Q at index
    ``h * (1 + 2 * S)``, K at source ``s`` at that plus ``1 + s`` and V at that plus ``1 + S + s``; the MLP of layer
    ``l`` is at ``8 * (1 + 2 * S) + l``.

    Parameters
    ----------
    ex : Mapping[str, Any]
        The exploration of a record of ``paths.json``.
    arrays : Mapping[str, np.ndarray]
        The grid's ``paths_<grid>.npz`` (``pathsreport.save_arrays``).
    key : str
        ``"m2"`` or ``"m1"``: the prefix of the exploration's arrays.
    n_kept : int

    Returns
    -------
    dict[str, Any]
        - ``scored``, ``scored_cf``: the scored position of the original, and the position at which the
          counterfactual's unpatched value is read; ``full`` (whether edges and recursion were run).
        - ``un``: the unpatched raw measurement, ``{"o": [mean, std], "c": [mean, std]}`` (original, counterfactual).
        - ``src``: the source positions, each ``[position, position in the counterfactual, kind]``.
        - ``mean``, ``std``, ``raw``, ``top``: per initial receiver in the order above, the mean and the standard
          deviation of the normalized measurement, the mean of the raw measurement after the patch
          (:func:`raw_means`), and the numbers of kept pairs per role of the top prediction (``None`` for M1).
        - ``score``: per K receiver (index ``h * S + s``) ``[the attention score in the original run, the score with the
          counterfactual's key]``; ``parts``: per K receiver the part of the change of each sender, in the order of
          :func:`sender_names` (``None`` where the edges were not asked for: offsets 50 and 99).
        - ``edges``: index of an initial receiver (as text) -> :func:`edges_data`, for the receivers that were edge-patched.
        - ``more``: the receivers the recursion reached, each ``{"kind", "layer", "head", "pos", "pos_cf", "query",
          "depth", "via": [sender, the receiver it was reached from], "mean", "std", "raw", "top", "edges"}``.
        - ``joints``: per joint set ``{"tag" (:func:`joint_tags`), "n" (how many inputs it replaces), "mean", "std",
          "raw", "top"}``, in the order of the saved file.
        - ``best``: index of the initial Q, K or V receiver with the largest mean; ``best_joint``: index in ``joints``
          of the set of one layer with the largest mean. The page opens on them.
    """
    sources = [[source["position"], source["position_counterfactual"], source["kind"]] for source in ex["sources"]]
    positions, n_sources = [source[0] for source in sources], len(sources)
    initial = {(node["kind"], node["layer"], node["head"], node["position"]): node for node in ex["nodes"] if node["depth"] == 0}
    order = [(kind, layer, head, position) for layer in range(N_LAYERS) for head in range(N_HEADS)
             for kind, places in (("q", [ex["scored"]]), ("k", positions), ("v", positions)) for position in places]
    order += [("mlp", layer, None, ex["scored"]) for layer in range(N_LAYERS)]
    assert sorted(map(str, order)) == sorted(map(str, initial)), (key, sorted(set(map(str, initial)) ^ set(map(str, order))))
    nodes = [initial[one] for one in order]

    keep, original, counterfactual = arrays["keep"], arrays[f"{key}_original"], arrays[f"{key}_counterfactual"]
    raw_node = dict(zip((str(name) for name in arrays[f"{key}_node_names"]), raw_means(arrays[f"{key}_nodes"], original, counterfactual, keep)))
    raw_joint = dict(zip((str(name) for name in arrays[f"{key}_joint_names"]), raw_means(arrays[f"{key}_joints"], original, counterfactual, keep)))
    raw_edge = dict(zip((str(name) for name in arrays[f"{key}_edge_names"]), raw_means(arrays[f"{key}_edges"], original, counterfactual, keep)))

    keys = [node for node in nodes if node["kind"] == "k"]
    assert len(keys) == N_LAYERS * N_HEADS * n_sources and all(node["score"] is not None for node in keys)
    parts = []
    for node in keys:
        senders = node["score"]["senders"]
        if senders is not None:
            assert [one["sender"] for one in senders] == sender_names(node["layer"], node["position"] != node["position_counterfactual"]), node["name"]
        parts.append(None if senders is None else [compact(one["mean"]) for one in senders])
    tags = joint_tags()
    joints = [{"tag": tags[joint["name"]], "n": len(joint["receivers"]), "mean": measured(joint["mean"]), "std": compact(joint["std"]),
               "raw": compact(raw_joint[joint["name"]], RAW_DECIMALS), "top": counts(joint["rates"], n_kept)} for joint in ex["joints"]]
    single = [index for index, node in enumerate(nodes) if node["kind"] != "mlp"]
    layered = [index for index, joint in enumerate(joints) if joint["tag"][0] == "L"]
    more = [{"kind": node["kind"], "layer": node["layer"], "head": node["head"], "pos": node["position"], "pos_cf": node["position_counterfactual"],
             "query": node["query"], "depth": node["depth"], "via": [node["reached_from"]["sender"], node["reached_from"]["receiver"]],
             "mean": measured(node["mean"]), "std": compact(node["std"]), "raw": compact(raw_node[node["name"]], RAW_DECIMALS),
             "top": counts(node["rates"], n_kept), "edges": edges_data(node, raw_edge, n_kept)} for node in ex["nodes"] if node["depth"] > 0]
    return {
        "scored": ex["scored"], "scored_cf": ex["scored_counterfactual"], "full": ex["full"],
        "un": {"o": [compact(ex["unpatched"]["original"]["mean"], RAW_DECIMALS), compact(ex["unpatched"]["original"]["std"], RAW_DECIMALS)],
               "c": [compact(ex["unpatched"]["counterfactual"]["mean"], RAW_DECIMALS), compact(ex["unpatched"]["counterfactual"]["std"], RAW_DECIMALS)]},
        "src": sources,
        "mean": [measured(node["mean"]) for node in nodes], "std": [compact(node["std"]) for node in nodes],
        "raw": [compact(raw_node[node["name"]], RAW_DECIMALS) for node in nodes],
        "top": None if nodes[0]["rates"] is None else [counts(node["rates"], n_kept) for node in nodes],
        "score": [[compact(node["score"]["original"], RAW_DECIMALS), compact(node["score"]["node"], RAW_DECIMALS)] for node in keys],
        "parts": parts if any(part is not None for part in parts) else None,
        "edges": {str(index): edges_data(node, raw_edge, n_kept) for index, node in enumerate(nodes) if node["edges"]},
        "more": more, "joints": joints,
        "best": max(single, key=lambda index: nodes[index]["mean"]),
        "best_joint": max(layered, key=lambda index: ex["joints"][index]["mean"]) if layered else None,
    }


def paths_data(folder: Path, rec: Mapping[str, Any]) -> dict[str, Any]:
    """The path patching of one grid (a record of ``paths.json``) as the page holds it.

    Returns
    -------
    dict[str, Any]
        ``reported``, ``n_kept``, ``kept_text``, ``full``; ``aligned`` and ``unaligned`` (the record's layout); ``m2``
        (:func:`exploration_data` of P-M2, ``None`` when the grid is not reported); ``m1`` (``{"reported", "why", "ex"}``:
        whether the contrast reports M1, why not, and :func:`exploration_data` of P-M1 or ``None``). The sentences of
        pair 0 are those of the grid's record of ``grids.json``.
    """
    m2, m1 = rec["m2"], rec["m1"]["exploration"]
    arrays = np.load(folder / rec["arrays"]) if (m2 or m1) else {}
    try:
        return {"reported": rec["reported"], "n_kept": rec["n_kept"], "kept_text": rec["kept_text"], "full": rec["full"],
                "aligned": rec["layout"]["aligned"], "unaligned": rec["layout"]["unaligned"],
                "m2": exploration_data(m2, arrays, "m2", rec["n_kept"]) if m2 else None,
                "m1": {"reported": rec["m1"]["reported"], "why": rec["m1"]["not_reported_because"],
                       "ex": exploration_data(m1, arrays, "m1", rec["n_kept"]) if m1 else None}}
    finally:
        if m2 or m1:
            arrays.close()


def attention_layers(run: Mapping[str, Any]) -> list[int]:
    """The layers whose heads can differ from the original run in a run of the attention tables: every layer for the two
    unpatched runs, and the layers above the patched site for an intervened run (a patch after Layer 1 leaves the heads
    of layers 0 and 1 as they are in the original run).

    Examples
    --------
    >>> attention_layers({"patch": None}), attention_layers({"patch": {"site": "Layer 1"}}), attention_layers({"patch": {"site": "Layer 2"}})
    ([0, 1, 2, 3], [2, 3], [3])
    """
    first = 0 if run["patch"] is None else SITE_LABELS.index(run["patch"]["site"])
    return list(range(first, N_LAYERS))


def weights_data(table: Mapping[str, Any], layers: Sequence[int]) -> dict[str, Any]:
    """The attention weights of one run and query: mean and standard deviation ``[head][position]`` for the heads of
    ``layers`` (two per layer, the lower layer first)."""
    rows = [N_HEADS * layer + head for layer in layers for head in range(N_HEADS)]
    return {"mean": [[compact(value) for value in table["mean"][row]] for row in rows],
            "std": [[compact(value, STD_DECIMALS) for value in table["std"][row]] for row in rows]}


def attention_data(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The attention tables of one grid (a record of ``attention.json``) as the page holds it.

    Returns
    -------
    dict[str, Any]
        - ``reported``, ``n_kept``, ``kept_text``.
        - ``ld``: the unpatched logit difference of M2, ``{"o": [mean, std], "c": [mean, std]}``.
        - ``runs``: per run of part (a), in the order of the record, ``{"key", "query", "layers", "mean", "std", "m2"}``.
          ``layers`` are the layers whose heads are held (:func:`attention_layers`; the heads of the other layers are
          those of the original run), ``mean`` and ``std`` ``[head][position]`` for those heads, and ``m2`` (intervened
          runs only) ``[mean, std, counts per role of the top prediction]`` of M2 at the original's M2 reading position.
        - ``verb``: part (b), query = the shared verb: ``{"original": {"mean", "std"}, "counterfactual": {"mean", "std"}}``
          for every head.
        A grid that is not reported has ``runs`` and ``verb`` ``None``.
    """
    base = {"reported": rec["reported"], "n_kept": rec["n_kept"], "kept_text": rec["kept_text"]}
    if not rec["reported"]:
        return {**base, "ld": None, "runs": None, "verb": None}
    runs = []
    for run in rec["runs"]:
        table, layers, m2 = rec["at_m2"][run["key"]], attention_layers(run), rec["m2"]["runs"].get(run["key"])
        assert table["query"] == run["query"]
        if run["patch"] is not None:  # the heads that are left out are the original run's
            original = rec["at_m2"]["original"]
            for row in range(N_HEADS * layers[0]):
                assert np.allclose(table["mean"][row], original["mean"][row], atol=1e-6) and np.allclose(table["std"][row], original["std"][row], atol=1e-6), (rec["name"], run["key"], row)
        runs.append({"key": run["key"], "query": run["query"], "layers": layers, **weights_data(table, layers),
                     "m2": None if m2 is None else [measured(m2["mean"]), compact(m2["std"]), counts(m2["role_rates"], rec["n_kept"])]})
    every = range(N_LAYERS)
    ld = {"o": [compact(rec["m2"]["ld_original"]["mean"], RAW_DECIMALS), compact(rec["m2"]["ld_original"]["std"], RAW_DECIMALS)],
          "c": [compact(rec["m2"]["ld_counterfactual"]["mean"], RAW_DECIMALS), compact(rec["m2"]["ld_counterfactual"]["std"], RAW_DECIMALS)]}
    return {**base, "ld": ld, "runs": runs, "verb": {key: weights_data(rec["at_shared_verb"][key], every) for key in ("original", "counterfactual")}}


def headfinal_data(folder: Path, rec: Mapping[str, Any]) -> dict[str, Any]:
    """The head-final residual patch of one grid (a record of ``headfinal.json``) as the page holds it.

    Returns
    -------
    dict[str, Any]
        ``reported``, ``n_kept``, ``kept_text``; ``columns`` (the patched positions, each ``{"name", "position",
        "position_counterfactual", "token", "token_counterfactual"}``); ``not_patched`` and ``not_patched_from`` (the
        record's); and, ``[site][column]``, ``mean`` and ``std`` of M2, ``raw`` (the mean of its logit difference after
        the patch, from the grid's ``.npz``) and ``top`` (the numbers of kept pairs per role of the top prediction);
        ``ld`` as in :func:`attention_data`. A grid that is not reported has ``None`` for the numbers.
    """
    columns = [{key: column[key] for key in ("name", "position", "position_counterfactual", "token", "token_counterfactual")} for column in rec["columns"]]
    base = {"reported": rec["reported"], "n_kept": rec["n_kept"], "kept_text": rec["kept_text"], "columns": columns,
            "not_patched": rec["not_patched"], "not_patched_from": rec["not_patched_from"]}
    if not rec["reported"]:
        return {**base, "mean": None, "std": None, "raw": None, "top": None, "ld": None}
    with np.load(folder / rec["arrays"]) as arrays:
        raw = arrays["ld"][arrays["keep"]].astype(np.float64).mean(0)
    sites, cells = range(len(rec["site_labels"])), range(len(columns))
    after = rec["roles"]["after"]
    ld = {"o": [compact(rec["m2"]["ld_original"]["mean"], RAW_DECIMALS), compact(rec["m2"]["ld_original"]["std"], RAW_DECIMALS)],
          "c": [compact(rec["m2"]["ld_counterfactual"]["mean"], RAW_DECIMALS), compact(rec["m2"]["ld_counterfactual"]["std"], RAW_DECIMALS)]}
    return {**base, "ld": ld,
            "mean": [[measured(value) for value in row] for row in rec["m2"]["mean"]], "std": [[compact(value) for value in row] for row in rec["m2"]["std"]],
            "raw": [[compact(raw[site, cell], RAW_DECIMALS) for cell in cells] for site in sites],
            "top": [[counts([after[role][site][cell] for role in range(len(ROLES))], rec["n_kept"]) for cell in cells] for site in sites]}


def follow_data(folder: Path, seed: int) -> dict[str, Any]:
    """The three follow-up experiments of one seed as the page holds them: ``paths`` (grid name -> :func:`paths_data`),
    ``attention`` (-> :func:`attention_data`) and ``headfinal`` (-> :func:`headfinal_data`). An experiment whose file is
    not in the seed's folder has no grid.

    Examples
    --------
    >>> follow_data(Path("no/such/folder"), 42)
    {'paths': {}, 'attention': {}, 'headfinal': {}}
    """
    return {"paths": {name: paths_data(folder, rec) for name, rec in read_paths(folder / PATHS_FILE, seed).items()},
            "attention": {name: attention_data(rec) for name, rec in read_grids(folder / ATTENTION_FILE, seed).items()},
            "headfinal": {name: headfinal_data(folder, rec) for name, rec in read_grids(folder / HEADFINAL_FILE, seed).items()}}


def seed_data(results: Path, seed: int) -> dict[str, Any]:
    """Everything the page holds of one seed.

    Returns
    -------
    dict[str, Any]
        ``seed``; ``grids`` (name -> :func:`grid_data`); ``summaries`` (name -> :func:`grid_summary`); ``prefix`` (the
        seed's ``prefix_check.json`` or ``None``); ``other_kinds`` (:func:`other_kinds`); ``paths``, ``attention`` and
        ``headfinal`` (:func:`follow_data`: the three follow-up experiments, by grid name).
    """
    folder = results / f"seed{seed}"
    records = read_grids(folder / GRIDS_FILE, seed)
    return {"seed": seed, "grids": {name: grid_data(rec) for name, rec in records.items()},
            "summaries": {name: grid_summary(rec) for name, rec in records.items()},
            "prefix": read_json(folder / PREFIX_FILE), "other_kinds": other_kinds(folder, records.values()), **follow_data(folder, seed)}


def contrast_tile(name: str, records: Iterable[Mapping[str, Any]] = ()) -> dict[str, str]:
    """What a tile of the contrast picker says: the clause the shared verb closes in each sentence, and the note.

    Taken from a record of the contrast when there is one, else from ``contrasts.contrast`` (the two agree).

    Examples
    --------
    >>> contrast_tile("C4")
    {'closes_adjective': 'relative clause 2', 'closes_verb': 'relative clause 1', 'note': 'on the subject'}
    """
    source = next((rec for rec in records if rec["contrast"] == name), None)
    if source is None:
        which = contrast(name)
        source = {"closes_adjective": which.closes_adjective, "closes_verb": which.closes_verb, "note": which.note}
    return {key: source[key] for key in ("closes_adjective", "closes_verb", "note")}


def direction_data(direction: str) -> dict[str, str]:
    """A direction for the picker: its name, the two sentences, and a plain gloss.

    Examples
    --------
    >>> direction_data("verb_into_adj")["gloss"]
    'verb sentence copied into adjective sentence'
    """
    original, counterfactual = SENTENCE_NAMES[direction]
    return {"name": direction, "original": original, "counterfactual": counterfactual, "gloss": f"{counterfactual} copied into {original}"}


def page_data(results: Path = RESULTS) -> dict[str, Any]:
    """Everything the script of the page reads.

    Parameters
    ----------
    results : Path
        The folder of the seeds' folders (``seed42/grids.json``, ...) and of ``limit_split.json``.

    Returns
    -------
    dict[str, Any]
        - ``seed_list``: :func:`seeds_on_disk`; ``seeds``: seed (as text) -> :func:`seed_data`.
        - ``contrast_order``, ``contrast_groups`` (``{"label", "names"}``), ``contrasts`` (name -> :func:`contrast_tile`),
          ``variants``, ``variant_gloss``, ``directions`` (:func:`direction_data`), ``offsets``, ``measurements``
          (``{"key", "name", "gloss"}``): the pickers.
        - ``site_labels``, ``roles``, ``tag_text``, ``carries``, ``partial``, ``min_kept``, ``near_errors``, ``step``.
        - ``default``: the state the page opens in (``contrast``, ``variant``, ``direction``, ``seed``, ``offset``,
          ``site``, ``colour``).
        - ``limit_split``: ``limit_split.json`` or ``None``.
        - ``heads`` (``L0H0`` to ``L3H1``, the order of every list of heads), ``n_layers``, ``n_heads``; ``attention_runs``
          (the eight runs of the attention tables, each ``{"key", "label", "word", "site"}``) and ``default_run``.

    Examples
    --------
    >>> data = page_data(Path("no/such/results"))
    >>> data["seed_list"], data["contrast_groups"][1], data["contrasts"]["C1"]["closes_verb"], data["default"]["direction"]
    ([], {'label': 'Trained versions', 'names': ['C1-trained', 'C2-trained', 'C3-trained']}, 'matrix clause', 'adj_into_verb')
    """
    seeds = {str(seed): seed_data(results, seed) for seed in seeds_on_disk(results)}
    records = [rec for seed in seeds.values() for rec in seed["grids"].values()]
    default = {"contrast": CONTRAST_NAMES[0], "variant": VARIANTS[0], "direction": DEFAULT_DIRECTION, "seed": int(next(iter(seeds), 0)) or None,
               "offset": MAIN_OFFSET, "site": DEFAULT_SITE, "colour": MEASUREMENTS[0][0]}
    return {
        "experiment": "exp5", "step": STEP, "seed_list": [int(seed) for seed in seeds], "seeds": seeds,
        "contrast_order": list(CONTRAST_NAMES), "contrast_groups": [{"label": label, "names": list(names)} for label, names in CONTRAST_GROUPS],
        "contrasts": {name: contrast_tile(name, records) for name in CONTRAST_NAMES},
        "variants": list(VARIANTS), "variant_gloss": dict(VARIANT_GLOSS), "directions": [direction_data(direction) for direction in DIRECTIONS],
        "offsets": list(OFFSETS), "measurements": [{"key": key, "name": name, "gloss": gloss} for key, name, gloss in MEASUREMENTS],
        "site_labels": list(SITE_LABELS), "roles": list(ROLES), "tag_text": {tag: TAG_TEXT[tag] for tag in OTHER_TAGS},
        "carries": CARRIES, "partial": PARTIAL, "min_kept": MIN_KEPT, "near_errors": NEAR_ERRORS, "default": default,
        "limit_split": read_json(results / SPLIT_FILE),
        "heads": [f"L{layer}H{head}" for layer in range(N_LAYERS) for head in range(N_HEADS)], "n_layers": N_LAYERS, "n_heads": N_HEADS,
        "attention_runs": [{"key": key, "label": f"{key} run, unpatched", "word": None, "site": None} for key in UNPATCHED_RUNS]
                          + [{"key": patch.key, "label": patch.label, "word": patch.word, "site": patch.site} for patch in PATCHES],
        "default_run": DEFAULT_RUN,
    }


# ----------------------------------------------------------------------------------------------------------------------
# reading numbers out of records, and writing them
# ----------------------------------------------------------------------------------------------------------------------

def verb_column(rec: Mapping[str, Any]) -> int:
    """Index of the shared verb's column in a ``[site][position]`` list of a record.

    Examples
    --------
    >>> verb_column({"positions": [1, 2, 3, 4, 5], "layout": {"verb": 5, "swap": 3}})
    4
    """
    return rec["positions"].index(rec["layout"]["verb"])


def swap_column(rec: Mapping[str, Any]) -> int:
    """Index of the swapped word's column in a ``[site][position]`` list of a record.

    Examples
    --------
    >>> swap_column({"positions": [1, 2, 3, 4, 5], "layout": {"verb": 5, "swap": 3}})
    2
    """
    return rec["positions"].index(rec["layout"]["swap"])


def at_verb(rec: Mapping[str, Any], key: str, site: int, what: str = "mean") -> float:
    """A statistic of a measurement of a record at the shared verb, at the site with index ``site``.

    Examples
    --------
    >>> rec = {"positions": [1, 2], "layout": {"verb": 2, "swap": 1}, "m2": {"mean": [[0.0, 0.1], [0.2, 0.3]]}}
    >>> at_verb(rec, "m2", 1)
    0.3
    """
    return rec[key][what][site][verb_column(rec)]


def standard_error(rec: Mapping[str, Any], key: str, site: int, column: int) -> float:
    """The standard error of a cell's mean: its saved standard deviation divided by the square root of the kept count.

    Examples
    --------
    >>> standard_error({"n_kept": 64, "m2": {"std": [[0.16]]}}, "m2", 0, 0)
    0.02
    """
    return rec[key]["std"][site][column] / math.sqrt(rec["n_kept"])


def on_cut_off(mean: float, error: float, cut: float = CARRIES) -> bool:
    """Whether a mean is within :data:`NEAR_ERRORS` standard errors of a cut-off.

    Examples
    --------
    >>> on_cut_off(0.52, 0.02), on_cut_off(0.56, 0.02), on_cut_off(0.47, 0.02)
    (True, False, True)
    """
    return abs(mean - cut) < NEAR_ERRORS * error


def carrying_sites(rec: Mapping[str, Any]) -> list[int]:
    """The sites of :data:`LAYERS` at which M2 carries at the shared verb.

    Examples
    --------
    >>> rec = {"positions": [1], "layout": {"verb": 1, "swap": 1}, "m2": {"mean": [[1.0], [0.1], [0.5], [0.7], [0.0]]}}
    >>> carrying_sites(rec)
    [2, 3]
    """
    return [site for site in LAYERS if at_verb(rec, "m2", site) >= CARRIES]


def number(value: float, decimals: int = 2, signed: bool = False) -> str:
    """A number as the page writes it: a true minus sign, a plus sign when ``signed``.

    A negative number that rounds to zero keeps its minus sign, as in the README's tables; it is never given a plus.

    Examples
    --------
    >>> number(0.4854), number(-0.0004), number(-6.611, 1, signed=True), number(15.8, 1, signed=True), number(-0.034, 1, signed=True), number(0.0)
    ('0.49', '−0.00', '−6.6', '+15.8', '−0.0', '0.00')
    """
    digits = f"{abs(value):.{decimals}f}"
    return ("−" if value < 0 else "+" if signed else "") + digits


def measure(value: float) -> str:
    """A mean of M2 or M1 beside its verdict: two decimals, and more where two would read as a cut-off the mean is below.

    A mean of 0.198562 is below the cut-off 0.2, and "0.20" beside the verdict "below 0.2" would contradict it. The
    script of the page writes the cells in the same way.

    Examples
    --------
    >>> measure(0.2304), measure(0.198562), measure(0.4996), measure(0.2), measure(-0.004)
    ('0.23', '0.199', '0.4996', '0.20', '−0.00')
    """
    for decimals in range(2, 7):
        text = number(value, decimals)
        if not any(value < cut <= float(text.replace("−", "-")) for cut in (PARTIAL, CARRIES)):
            break
    return text


def span(values: Iterable[float], decimals: int = 2, signed: bool = False) -> str:
    """The range of some numbers as ``low to high``, or one number when the two are written alike.

    Examples
    --------
    >>> span([0.971, 1.0017, 0.99]), span([1.0, 1.0]), span([-6.61, 15.8], 1, signed=True)
    ('0.97 to 1.00', '1.00', '−6.6 to +15.8')
    """
    values = list(values)
    low, high = number(min(values), decimals, signed), number(max(values), decimals, signed)
    return low if low == high else f"{low} to {high}"


def count_span(counts: Iterable[int]) -> str:
    """The range of some counts as ``low to high``, or one count.

    Examples
    --------
    >>> count_span([7, 16, 9]), count_span([3, 3])
    ('7 to 16', '3')
    """
    counts = list(counts)
    return str(min(counts)) if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}"


def names_text(names: Sequence[Any], last: str = "and") -> str:
    """Some names as an English list.

    Examples
    --------
    >>> names_text(["C2"]), names_text(["C2", "C2-trained"]), names_text([43, 44, 45]), names_text([50, 99], "or")
    ('C2', 'C2 and C2-trained', '43, 44 and 45', '50 or 99')
    """
    names = [str(name) for name in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" {last} " + names[-1]


def seeds_text(seeds: Sequence[int], last: str = "and") -> str:
    """Some seeds as ``seed 42`` or ``seeds 42, 43 and 44``.

    Examples
    --------
    >>> seeds_text([42]), seeds_text([42, 43, 45])
    ('seed 42', 'seeds 42, 43 and 45')
    """
    return ("seed " if len(seeds) == 1 else "seeds ") + names_text(seeds, last)


def offsets_text(offsets: Sequence[int], last: str = "and") -> str:
    """Some offsets as ``offset 0`` or ``offsets 50 and 99``.

    Examples
    --------
    >>> offsets_text([0]), offsets_text([50, 99])
    ('offset 0', 'offsets 50 and 99')
    """
    return ("offset " if len(offsets) == 1 else "offsets ") + names_text(offsets, last)


def sites_text(sites: Sequence[int]) -> str:
    """Some sites, by index, as ``Layer 1`` or ``Layers 0 and 1``.

    Examples
    --------
    >>> sites_text([2]), sites_text([1, 2]), sites_text([1, 2, 3])
    ('Layer 1', 'Layers 0 and 1', 'Layers 0, 1 and 2')
    """
    labels = [SITE_LABELS[site] for site in sites]
    if len(labels) == 1 or not all(label.startswith("Layer ") for label in labels):
        return names_text(labels)
    return "Layers " + names_text([label.removeprefix("Layer ") for label in labels])


def grid_words(rec: Mapping[str, Any], offset: bool = False) -> str:
    """A grid in words: ``seed 42, C3 bare`` (and its offset when asked).

    Examples
    --------
    >>> grid_words({"seed": 42, "contrast": "C3", "variant": "bare", "offset": 50}), grid_words({"seed": 42, "contrast": "C3", "variant": "bare", "offset": 50}, True)
    ('seed 42, C3 bare', 'seed 42, C3 bare at offset 50')
    """
    return f"seed {rec['seed']}, {rec['contrast']} {rec['variant']}" + (f" at offset {rec['offset']}" if offset else "")


def show(rec: Mapping[str, Any], site: int, position: int | None = None, label: str | None = None, colour: str = "m2") -> dict[str, Any]:
    """A "Show this in the explorer" control: its label, and the state of the explorer that shows one cell of a grid.

    Parameters
    ----------
    rec : Mapping[str, Any]
        The record of the grid.
    site : int
        Index of the site of the cell in ``config.SITE_LABELS``.
    position : int, optional
        Patched position of the cell; default the shared verb.
    label : str, optional
        Default: the grid and the cell in words.
    colour : str
        Key of the measurement that colours the picture.

    Examples
    --------
    >>> rec = {"contrast": "C1", "variant": "bare", "direction": "verb_into_adj", "seed": 42, "offset": 0, "layout": {"swap": 3, "verb": 5}}
    >>> show(rec, 2)  # doctest: +NORMALIZE_WHITESPACE
    {'label': 'seed 42, C1 bare, verb_into_adj: the shared verb, Layer 1',
     'state': {'contrast': 'C1', 'variant': 'bare', 'direction': 'verb_into_adj', 'seed': 42, 'offset': 0, 'site': 'Layer 1', 'position': 5, 'colour': 'm2'}}
    """
    position = rec["layout"]["verb"] if position is None else position
    role = {rec["layout"]["swap"]: "the swapped word", rec["layout"]["verb"]: "the shared verb"}.get(position, f"position {position}")
    state = {key: rec[key] for key in ("contrast", "variant", "direction", "seed", "offset")} | {"site": SITE_LABELS[site], "position": position, "colour": colour}
    words = f"{grid_words(rec, rec['offset'] != MAIN_OFFSET)}, {rec['direction']}: {role}, {SITE_LABELS[site]}"
    return {"label": label or words, "state": state}


# ----------------------------------------------------------------------------------------------------------------------
# "What this grid shows": the selected grid in a few sentences
# ----------------------------------------------------------------------------------------------------------------------

def near_sentence(rec: Mapping[str, Any]) -> str:
    """The sentence of :func:`grid_summary` on the means of M2 at the shared verb that are on a cut-off; empty when none is.

    Every cell after layers 0, 1 and 2 is tested against both cut-offs, whatever its verdict: a mean just below a
    cut-off is as little firm as one just above it.

    Examples
    --------
    >>> rec = {"positions": [1], "layout": {"verb": 1, "swap": 1}, "n_kept": 64,
    ...        "m2": {"mean": [[1.0], [0.21], [0.49], [0.9], [0.0]], "std": [[0.0], [0.16], [0.08], [0.1], [0.0]]}}
    >>> near_sentence(rec)  # doctest: +NORMALIZE_WHITESPACE
    ' The mean after Layer 1 is within two standard errors of the cut-off 0.5 (standard error 0.010), and the mean after Layer 0 is within two standard
    errors of the cut-off 0.2 (standard error 0.020), so those verdicts are not firm.'
    >>> near_sentence({**rec, "n_kept": 6400})
    ''
    """
    verb, parts, cells = verb_column(rec), [], 0
    for cut in (CARRIES, PARTIAL):
        near = [site for site in LAYERS if on_cut_off(at_verb(rec, "m2", site), standard_error(rec, "m2", site, verb), cut)]
        if near:
            errors = names_text([number(standard_error(rec, "m2", site, verb), 3) for site in near])
            many = len(near) > 1
            parts.append(f"the mean{'s' if many else ''} after {sites_text(near)} {'are' if many else 'is'} within two standard errors of the cut-off {cut} "
                         f"(standard error{'s' if many else ''} {errors})")
            cells += len(near)
    if not parts:
        return ""
    text = ", and ".join(parts)
    return f" {text[0].upper()}{text[1:]}, so {'those verdicts are' if cells > 1 else 'that verdict is'} not firm."


def grid_summary(rec: Mapping[str, Any]) -> list[str]:
    """What one grid shows, in three to five sentences; every number is the record's.

    Parameters
    ----------
    rec : Mapping[str, Any]
        A record of ``grids.json``, reported or not.

    Returns
    -------
    list[str]
        For a reported grid: M2 at the shared verb after layers 0, 1 and 2 with its verdict, flip rates and the means
        that are on a cut-off (:func:`near_sentence`); M2 at the swapped word; M1 (or why it is not reported); the
        control M0 and the kept count; and, in ``verb_into_adj``, the caution about that direction. For a grid that is
        not reported: its kept count and how many pairs of each sentence are translated.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> from experiments.exp5.gridreport import record
    >>> grid_summary(record(blank_grid("C1", "bare", "verb_into_adj"), 43))[0]
    'This grid is not reported: 0 of 64 pairs translated, fewer than the 16 a grid needs. The model translates the adjective sentence in 0 of the 64 pairs and the verb sentence in 0.'
    """
    if not rec["reported"]:
        return [f"This grid is not reported: {rec['kept_text']}, fewer than the {rec['min_kept']} a grid needs. The model translates the {rec['original']} in "
                f"{rec['n_translated_original']} of the {rec['n_pairs']} pairs and the {rec['counterfactual']} in {rec['n_translated_counterfactual']}.",
                "The picture still shows pair 0 and where each measurement is read; no cell has a number."]
    layout, verb, swap = rec["layout"], verb_column(rec), swap_column(rec)
    means = [at_verb(rec, "m2", site) for site in LAYERS]
    carrying = carrying_sites(rec)
    partial = [site for site in LAYERS if PARTIAL <= at_verb(rec, "m2", site) < CARRIES]
    first = (f"M2 at the shared verb (position {layout['verb']}) is {measure(means[0])} after Layer 0, {measure(means[1])} after Layer 1 and "
             f"{measure(means[2])} after Layer 2.")
    if carrying:
        flips = names_text([number(rec["flip_rate"][site][verb]) for site in carrying])
        first += f" It carries after {sites_text(carrying)} (flip rate {flips})."
    elif partial:
        first += f" It is partial after {sites_text(partial)} and carries at none of the three."
    else:
        first += " It neither carries nor is partial at any of the three."
    first += near_sentence(rec)
    at_swap = [rec["m2"]["mean"][site][swap] for site in (0, *LAYERS)]
    second = (f"At the swapped word (position {layout['swap']}) M2 is {measure(at_swap[0])} at the Embedding and {measure(at_swap[1])}, {measure(at_swap[2])} and "
              f"{measure(at_swap[3])} after Layers 0, 1 and 2; that column mixes the clause decision with the identity of the swapped word.")
    if rec["m1"]["reported"]:
        m1 = [at_verb(rec, "m1", site) for site in LAYERS]
        third = f"M1 at the shared verb is {measure(m1[0])}, {measure(m1[1])} and {measure(m1[2])} after Layers 0, 1 and 2."
    else:
        third = f"M1 is not reported for {rec['contrast']}: {rec['m1']['not_reported_because']}."
    quiet = max(abs(rec["m0"]["mean"][site][verb]) for site in range(len(SITE_LABELS)))
    fourth = (f"The control M0 is {number(rec['m0']['mean'][1][swap])} at the swapped word after Layer 0, and its largest absolute mean at the shared "
              f"verb, over the five sites, is {number(quiet, 3)}. {rec['kept_text']}.")
    out = [first, second, third, fourth]
    if rec["direction"] == VERB_INTO_ADJ:
        other, flip = (max(values[site][verb] for site in LAYERS) for values in (rec["roles"]["after"][ROLES.index("other")], rec["flip_rate"]))
        out.append("Caution for `verb_into_adj`: the swapped verb is not in the original, so the patch has to bring its identity as well as the clause decision. "
                   f"With the patch at the shared verb after Layer 0, 1 or 2, the largest share of the kept pairs with another word as the top prediction is "
                   f"{number(other)}, and with the counterfactual's word {number(flip)}. A mean near {CARRIES} here says that the shared verb is no longer "
                   "preferred, not that the swapped verb is written.")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# the findings across the seeds: every number is computed from the data of the page
# ----------------------------------------------------------------------------------------------------------------------

def all_records(data: Mapping[str, Any], reported: bool | None = True) -> list[Record]:
    """Every record of the page's data, seed by seed in the order of ``gridreport.order``.

    Parameters
    ----------
    data : Mapping[str, Any]
        :func:`page_data`.
    reported : bool, optional
        ``True``: the reported grids; ``False``: the others; ``None``: all.
    """
    return [rec for seed in data["seed_list"] for rec in sorted(data["seeds"][str(seed)]["grids"].values(), key=order)
            if reported is None or rec["reported"] == reported]


def pick(records: Iterable[Mapping[str, Any]], seed: int | None = None, direction: str | None = None, offset: int | None = None,
         m1: bool = False) -> list[Mapping[str, Any]]:
    """The records of one seed, direction and offset (each optional); with ``m1``, those that report M1.

    Examples
    --------
    >>> recs = [{"seed": 42, "direction": "adj_into_verb", "offset": 0, "m1": {"reported": False}}, {"seed": 43, "direction": "adj_into_verb", "offset": 0, "m1": {"reported": True}}]
    >>> len(pick(recs, direction="adj_into_verb")), len(pick(recs, seed=42)), len(pick(recs, m1=True))
    (2, 1, 1)
    """
    return [rec for rec in records if (seed is None or rec["seed"] == seed) and (direction is None or rec["direction"] == direction)
            and (offset is None or rec["offset"] == offset) and (not m1 or rec["m1"]["reported"])]


def finding_ran(data: Mapping[str, Any]) -> Finding:
    """How many grids ran, how many are reported, and which are not."""
    every, missing = all_records(data, None), all_records(data, False)
    seeds = data["seed_list"]
    pairs = sorted({rec["n_pairs"] for rec in every})
    body = [f"{len(every)} grids were run: {len(seeds)} seeds ({names_text(seeds)}), {len({rec['contrast'] for rec in every})} contrasts, "
            f"{len({rec['variant'] for rec in every})} variants, {len({rec['direction'] for rec in every})} directions and "
            f"{len({rec['offset'] for rec in every})} offsets, with {names_text(pairs)} pairs each. Every seed is one checkpoint, at step {data['step']:,}.",
            f"{len(every) - len(missing)} of the {len(every)} are reported. A pair is kept when the model translates both of its sentences, and a grid "
            f"with fewer than {data['min_kept']} kept pairs is not reported."]
    for seed in seeds:
        mine = [rec for rec in missing if rec["seed"] == seed]
        if not mine:
            continue
        kept = {}  # (contrast, variant, offset) -> the kept counts of its grids; the two directions keep the same pairs
        for rec in mine:
            kept.setdefault((rec["contrast"], rec["variant"], rec["offset"]), set()).add(rec["n_kept"])
        parts = [f"{name} {variant} at offset {offset} ({names_text(sorted(counts))} kept)" for (name, variant, offset), counts in kept.items()]
        body.append(f"- Seed {seed}: {len(mine)} grids are not reported, both directions of {'; '.join(parts)}.")
    full = [seed for seed in seeds if not any(rec["seed"] == seed for rec in missing)]
    if full:
        body.append(f"- {seeds_text(full).capitalize()} report{'s' if len(full) == 1 else ''} every grid.")
    if missing and not any(rec["trained_verb"] for rec in missing):
        names = [name for name in CONTRAST_NAMES if any(rec["contrast"] == name for rec in missing)]
        body.append(f"Every grid that is not reported is of {names_text(names, 'or')}, whose verb sentence is of a held-out frame. The kept count changes with "
                    "the offset, so a contrast can be reported at one offset and not at another.")
    shows = []
    if missing:
        shows.append(show(missing[0], SITE_LABELS.index(DEFAULT_SITE), label=f"a grid that is not reported: {grid_words(missing[0], True)}"))
    short = [rec for rec in all_records(data) if rec["n_kept"] < rec["n_pairs"]]
    if short:
        fewest = min(short, key=lambda rec: rec["n_kept"])
        shows.append(show(fewest, SITE_LABELS.index(DEFAULT_SITE), label=f"the reported grid with the fewest kept pairs ({fewest['n_kept']}): {grid_words(fewest, True)}"))
    return {"id": "ran", "title": f"What ran: {len(every)} grids, {len(every) - len(missing)} reported", "body": body, "shows": shows}


def carrying_row(grids: Sequence[Mapping[str, Any]]) -> str:
    """One cell of the tables of carrying grids: ``5 of 16 (0 / 5 / 0)``.

    The grids that carry at the shared verb, of the grids given, and in brackets how many carry after layer 0, layer 1
    and layer 2.

    Examples
    --------
    >>> rec = {"positions": [1], "layout": {"verb": 1, "swap": 1}, "m2": {"mean": [[1.0], [0.1], [0.5], [0.7], [0.0]]}}
    >>> carrying_row([rec, rec])
    '2 of 2 (0 / 2 / 2)'
    """
    per = [sum(at_verb(rec, "m2", site) >= CARRIES for rec in grids) for site in LAYERS]
    return f"{sum(bool(carrying_sites(rec)) for rec in grids)} of {len(grids)} ({' / '.join(str(count) for count in per)})"


def finding_carries(data: Mapping[str, Any]) -> Finding:
    """``adj_into_verb``: how many grids carry at the shared verb, per seed and offset."""
    records, seeds = all_records(data), data["seed_list"]
    table = {"head": ["Seed", *(f"Offset {offset}" for offset in OFFSETS)],
             "rows": [[str(seed), *(carrying_row(pick(records, seed, ADJ_INTO_VERB, offset)) for offset in OFFSETS)] for seed in seeds]}
    shares = {(seed, offset): (sum(bool(carrying_sites(rec)) for rec in grids), len(grids))
              for seed in seeds for offset in OFFSETS if (grids := pick(records, seed, ADJ_INTO_VERB, offset))}
    always = [seed for seed in seeds if all(shares[key][0] for key in shares if key[0] == seed)]
    low, high = (pick_one(shares, key=lambda key: shares[key][0] / shares[key][1]) for pick_one in (min, max))
    body = ["Direction `adj_into_verb`, the cleaner direction for the shared verb: both verbs are in the original, and a cell that carries means that, on "
            "average over the kept pairs, the model now prefers the shared verb as the relative clause's verb (the next finding says in how many pairs it "
            f"becomes the top prediction). A grid carries here when the mean of M2 at the shared verb is at least {CARRIES} "
            "after Layer 0, Layer 1 or Layer 2. The table counts the reported grids that carry (both variants) and, in brackets, the grids that carry after "
            "Layer 0 / Layer 1 / Layer 2.", table,
            (f"In every seed at least one grid carries at every offset. " if always == list(seeds) else
             f"At least one grid carries at every offset in {seeds_text(always)} only. " if always else "No seed has a carrying grid at every offset. ")
            + f"The smallest share is seed {low[0]} at offset {low[1]} ({shares[low][0]} of {shares[low][1]}), the largest seed {high[0]} at offset {high[1]} "
              f"({shares[high][0]} of {shares[high][1]}). A whole-residual patch locates the information by position and layer; it does not name the "
              "components that write or read it."]
    shows = []
    for seed in seeds:
        grids = pick(records, seed, ADJ_INTO_VERB, MAIN_OFFSET)
        if grids:
            best = max(grids, key=lambda rec: max(at_verb(rec, "m2", site) for site in LAYERS))
            site = max(LAYERS, key=lambda site: at_verb(best, "m2", site))
            shows.append(show(best, site, label=f"seed {seed}'s largest cell at the shared verb, offset {MAIN_OFFSET}: {best['contrast']} {best['variant']}, "
                                                f"{SITE_LABELS[site]} ({number(at_verb(best, 'm2', site))})"))
    title = ("adj_into_verb: a patch of one cell at the shared verb can carry, in every seed" if always == list(seeds) else
             "adj_into_verb: grids that carry at the shared verb, per seed and offset")
    return {"id": "carries", "title": title, "body": body, "shows": shows}


def finding_flip(data: Mapping[str, Any]) -> Finding:
    """``adj_into_verb``: the flip rate in the cells that carry and in the others, and how often another word is on top."""
    records = pick(all_records(data), direction=ADJ_INTO_VERB)
    carrying, others = {}, {}
    for offset in OFFSETS:
        cells = [(at_verb(rec, "m2", site), rec["flip_rate"][site][verb_column(rec)]) for rec in pick(records, offset=offset) for site in LAYERS]
        carrying[offset] = [flip for mean, flip in cells if mean >= CARRIES]
        others[offset] = [flip for mean, flip in cells if mean < CARRIES]
    other = ROLES.index("other")
    top = {seed: max((rec["roles"]["after"][other][site][verb_column(rec)], rec["name"], site) for rec in pick(records, seed) for site in range(len(SITE_LABELS)))
           for seed in data["seed_list"] if pick(records, seed)}
    most = max(top, key=lambda seed: top[seed][0])
    most_rec, most_site = data["seeds"][str(most)]["grids"][top[most][1]], top[most][2]
    never = [seed for seed in top if top[seed][0] == 0]
    at_swap = max(((rec["roles"]["after"][other][site][swap_column(rec)], rec, site) for rec in records for site in range(len(SITE_LABELS))),
                  key=lambda cell: cell[0])
    body = ["The flip rate of a cell is the share of the kept pairs whose top prediction becomes the counterfactual's word, here the shared verb. In "
            "`adj_into_verb`, over the shared-verb cells after Layers 0, 1 and 2 of every reported grid:",
            *(f"- Offset {offset}: {span(carrying[offset])} in the {len(carrying[offset])} cells that carry; in the {len(others[offset])} that do not, the "
              f"largest is {number(max(others[offset]))}." for offset in OFFSETS),
            f"With the patch at the shared verb, at any of the five sites and any offset, the largest share of the kept pairs of a grid whose top prediction "
            f"is another word than the two verbs is {number(top[most][0])} ({grid_words(most_rec, True)}, {SITE_LABELS[most_site]})"
            + (f"; it is 0 in {seeds_text(never)}." if never else ".")
            + " So with the patch at the shared verb, the top prediction in this direction is nearly always one of the two verbs. That is not so for a "
              f"patch at the swapped word: there the largest such share is {number(at_swap[0])} ({grid_words(at_swap[1], True)}, {SITE_LABELS[at_swap[2]]})."]
    title = f"adj_into_verb: the flip rate follows the mean ({span(flip for values in carrying.values() for flip in values)} in the cells that carry)"
    lowest = min((rec for rec in records if carrying_sites(rec)), key=lambda rec: min(rec["flip_rate"][site][verb_column(rec)] for site in carrying_sites(rec)))
    site = min(carrying_sites(lowest), key=lambda site: lowest["flip_rate"][site][verb_column(lowest)])
    return {"id": "flip", "title": title, "body": body,
            "shows": [show(lowest, site, label=f"the carrying cell with the lowest flip rate: {grid_words(lowest, True)}, {SITE_LABELS[site]}"),
                      show(most_rec, most_site, label=f"the cell with the most other words on top ({number(top[most][0])}): {grid_words(most_rec, True)}, "
                                                      f"{SITE_LABELS[most_site]}")]}


def finding_layer(data: Mapping[str, Any]) -> Finding:
    """``adj_into_verb``: after which layers the shared verb carries, per seed."""
    records, last = pick(all_records(data), direction=ADJ_INTO_VERB), LAYERS[-1]
    counts = {seed: [sum(at_verb(rec, "m2", last) >= CARRIES for rec in pick(records, seed, offset=offset)) for offset in OFFSETS]
              for seed in data["seed_list"] if pick(records, seed)}
    largest = {seed: max(at_verb(rec, "m2", last) for rec in pick(records, seed)) for seed in counts}
    never, some = [seed for seed in counts if not any(counts[seed])], [seed for seed in counts if any(counts[seed])]
    early = {seed: [sum(at_verb(rec, "m2", site) >= CARRIES for rec in pick(records, seed)) for site in LAYERS[:-1]] for seed in counts}
    body = ["Direction `adj_into_verb`; every count and mean of this finding is over the reported grids of that direction."]
    if never:
        body.append(f"No grid of {seeds_text(never)} carries at the shared verb after Layer 2, at any offset. The largest mean there is "
                    f"{names_text([number(largest[seed]) for seed in never])}. Over the three offsets together, {'these seeds carry' if len(never) > 1 else 'this seed carries'} "
                    f"after Layer 0 in {names_text([early[seed][0] for seed in never])} cells and after Layer 1 in {names_text([early[seed][1] for seed in never])}.")
    if some:
        body.append(f"{seeds_text(some).capitalize()} {'carry' if len(some) > 1 else 'carries'} after Layer 2 in "
                    f"{count_span(count for seed in some for count in counts[seed])} grids per offset"
                    + (f" (seed by seed and offset by offset: {'; '.join(f'seed {seed}: ' + ', '.join(str(count) for count in counts[seed]) for seed in some)})."
                       if len(some) > 1 else "."))
    body.append("These are five checkpoints, one per seed. Nothing here says why they differ, and a cell that does not carry does not show that the "
                "position is unused: a single-cell patch leaves the run in a state the model does not produce by itself.")
    shows = []
    for seed in some + never:
        best = max(pick(records, seed, offset=MAIN_OFFSET) or pick(records, seed), key=lambda rec: at_verb(rec, "m2", last))
        shows.append(show(best, last, label=f"seed {seed}'s largest cell after Layer 2 at offset {best['offset']}: {best['contrast']} {best['variant']} "
                                            f"({number(at_verb(best, 'm2', last))})"))
    title = ("adj_into_verb: the seeds differ in the layer at which the shared verb carries" if never and some else
             "adj_into_verb: the layers at which the shared verb carries")
    return {"id": "layer", "title": title, "body": body, "shows": shows}


def contrast_status(records: Sequence[Mapping[str, Any]], seed: int, name: str) -> dict[int, list[str] | None]:
    """Per offset, the variants of one seed and contrast that carry at the shared verb in ``adj_into_verb``.

    Returns
    -------
    dict[int, list[str] or None]
        offset -> the variants that carry (possibly none); ``None`` where no variant is reported at that offset.
    """
    out = {}
    for offset in OFFSETS:
        grids = [rec for rec in pick(records, seed, ADJ_INTO_VERB, offset) if rec["contrast"] == name]
        out[offset] = [rec["variant"] for rec in grids if carrying_sites(rec)] if grids else None
    return out


def status_words(status: Mapping[int, list[str] | None], reported_variants: Mapping[int, int]) -> str | None:
    """Where a seed carries a contrast, in words; ``None`` when it carries at no offset.

    Examples
    --------
    >>> status_words({0: ["bare", "det"], 50: ["bare", "det"], 99: ["bare", "det"]}, {0: 2, 50: 2, 99: 2})
    'at every offset'
    >>> status_words({0: None, 50: ["bare", "det"], 99: ["bare", "det"]}, {0: 0, 50: 2, 99: 2})
    'at offsets 50 and 99 (not reported at offset 0)'
    >>> status_words({0: [], 50: ["det"], 99: []}, {0: 2, 50: 2, 99: 2})
    'at offset 50 only (det only)'
    >>> status_words({0: ["bare"], 50: ["det"], 99: ["bare"]}, {0: 2, 50: 2, 99: 2})
    'at every offset (one variant per offset)'
    >>> status_words({0: [], 50: [], 99: None}, {0: 2, 50: 2, 99: 0}) is None
    True
    >>> status_words({0: ["bare"], 50: ["bare"], 99: ["bare"]}, {0: 1, 50: 1, 99: 1})
    'at every offset (only bare is reported)'
    >>> status_words({0: ["bare", "det"], 50: ["det"], 99: ["det"]}, {0: 2, 50: 1, 99: 1})
    'at every offset (only det is reported at offsets 50 and 99)'
    >>> status_words({0: ["bare", "det"], 50: None, 99: ["det"]}, {0: 2, 50: 0, 99: 1})
    'at offsets 0 and 99 (not reported at offset 50; only det is reported at offset 99)'

    A seed carries a contrast at an offset when at least one variant carries there, so the words say where that rests
    on one variant: because the other does not carry (``det only``, ...) or because the other is not reported.
    """
    where = [offset for offset, variants in status.items() if variants]
    if not where:
        return None
    missing = [offset for offset, variants in status.items() if variants is None]
    everywhere = len(where) + len(missing) == len(status)
    text = "at every offset" if everywhere and not missing else f"at {offsets_text(where)}" + ("" if everywhere else " only")
    notes = [f"not reported at {offsets_text(missing)}"] if everywhere and missing else []
    single = [status[offset][0] for offset in where if len(status[offset]) == 1 and reported_variants[offset] > 1]
    if single and len(single) == len(where):
        notes.append(f"{single[0]} only" if len(set(single)) == 1 else "one variant per offset")
    elif single:
        notes.append("not in both variants at every one")
    alone: dict[str, list[int]] = {}  # the one reported variant -> the offsets at which it carries and the other is not reported
    for offset in where:
        if reported_variants[offset] == 1:
            alone.setdefault(status[offset][0], []).append(offset)
    notes += [f"only {variant} is reported" + ("" if offsets == where else f" at {offsets_text(offsets)}") for variant, offsets in alone.items()]
    return text + (f" ({'; '.join(notes)})" if notes else "")


def finding_contrast(data: Mapping[str, Any]) -> Finding:
    """``adj_into_verb``: which contrasts carry at the shared verb in which seeds."""
    records, seeds = all_records(data), data["seed_list"]
    body, in_all = ["Direction `adj_into_verb`. A seed carries a contrast at an offset when at least one of its two variants carries at the shared verb "
                    "after Layer 0, 1 or 2 there. Where that rests on one variant, the brackets say so: the other variant does not carry, or it is not "
                    "reported. Per contrast:"], []
    for name in CONTRAST_NAMES:
        groups: dict[str, list[int]] = {}
        nowhere, unreported = [], []
        for seed in seeds:
            status = contrast_status(records, seed, name)
            variants = {offset: sum(rec["contrast"] == name for rec in pick(records, seed, ADJ_INTO_VERB, offset)) for offset in OFFSETS}
            words = status_words(status, variants)
            if words:
                groups.setdefault(words, []).append(seed)
            elif all(value is None for value in status.values()):
                unreported.append(seed)
            else:
                nowhere.append(seed)
        parts = [f"{words} in {seeds_text(group)}" for words, group in groups.items()]
        if nowhere:
            parts.append(f"at no offset in {seeds_text(nowhere)}")
        if unreported:
            parts.append(f"not reported in {seeds_text(unreported)}")
        body.append(f"- {name}: " + "; ".join(parts) + ".")
        for offset in OFFSETS:
            reporting = [seed for seed in seeds if contrast_status(records, seed, name)[offset] is not None]
            if reporting and all(contrast_status(records, seed, name)[offset] for seed in reporting):
                in_all.append((name, offset))
    if in_all:
        body.append("A contrast carries in every seed that reports it at: " + "; ".join(f"{name} at offset {offset}" for name, offset in in_all) + ".")
    else:
        body.append("No contrast carries in every seed that reports it, at any of the three offsets.")
    if trained_difference(records):
        body.append("A contrast and its trained version are patched in the same cells (the same words at the same positions up to the shared verb); only "
                    "the rest of the sentence differs. They do not always agree: " + trained_difference(records) + ".")
    shows = []
    for name in ("C3", "C1"):
        for seed in seeds:
            rec = next((rec for rec in pick(records, seed, ADJ_INTO_VERB, MAIN_OFFSET) if rec["contrast"] == name and rec["variant"] == BARE), None)
            if rec:
                site = max(LAYERS, key=lambda site: at_verb(rec, "m2", site))
                shows.append(show(rec, site, label=f"{name} bare in seed {seed} ({number(at_verb(rec, 'm2', site))} after {SITE_LABELS[site]})"))
    title = "adj_into_verb: the seeds differ in the contrasts that carry" if not in_all else "adj_into_verb: which contrasts carry, per seed"
    return {"id": "contrast", "title": title, "body": body, "shows": shows}


def trained_difference(records: Sequence[Mapping[str, Any]]) -> str:
    """The largest difference between a contrast and its trained version, per base contrast, at the main offset.

    The difference is the largest absolute difference of the two means of M2 at the shared verb after layers 0 to 2,
    over the seeds and variants in which both grids of ``adj_into_verb`` are reported.
    """
    parts = []
    for name in ("C1", "C2", "C3"):
        best = None
        for rec in pick(records, direction=ADJ_INTO_VERB, offset=MAIN_OFFSET):
            if rec["contrast"] != name:
                continue
            twin = next((other for other in pick(records, rec["seed"], ADJ_INTO_VERB, MAIN_OFFSET)
                         if other["contrast"] == f"{name}-trained" and other["variant"] == rec["variant"]), None)
            if twin is None:
                continue
            gap = max(abs(at_verb(rec, "m2", site) - at_verb(twin, "m2", site)) for site in LAYERS)
            if best is None or gap > best[0]:
                best = (gap, rec)
        if best:
            parts.append(f"{number(best[0])} for {name} ({grid_words(best[1])}, {best[1]['n_kept']} kept pairs)")
    return f"at offset {MAIN_OFFSET} the largest difference of a mean of M2 at the shared verb is " + names_text(parts) if parts else ""


def finding_offsets(data: Mapping[str, Any]) -> Finding:
    """How M2 at the shared verb and its verdicts differ between the main offset and the other offsets."""
    records, seeds = all_records(data), data["seed_list"]
    by_key = {(rec["seed"], rec["contrast"], rec["variant"], rec["direction"], rec["offset"]): rec for rec in records}
    others = [offset for offset in OFFSETS if offset != MAIN_OFFSET]
    medians, changed, totals, largest = [], [], [], None
    for seed in seeds:
        for offset in others:
            gaps, differ, cells = [], 0, 0
            for rec in pick(records, seed, offset=offset):
                main = by_key.get((seed, rec["contrast"], rec["variant"], rec["direction"], MAIN_OFFSET))
                if main is None:
                    continue
                for site in LAYERS:
                    here, there = at_verb(main, "m2", site), at_verb(rec, "m2", site)
                    gaps.append(abs(there - here))
                    cells += 1
                    differ += at_verb(main, "m2", site, "verdict") != at_verb(rec, "m2", site, "verdict")
                    if largest is None or abs(there - here) > largest[0]:
                        largest = (abs(there - here), main, rec, site)
            if gaps:
                medians.append(float(np.median(gaps)))
                changed.append(differ)
                totals.append(cells)
    compared, flips = 0, []
    for rec in pick(records, direction=ADJ_INTO_VERB):
        main = by_key.get((rec["seed"], rec["contrast"], rec["variant"], ADJ_INTO_VERB, MAIN_OFFSET))
        if rec["offset"] == MAIN_OFFSET or main is None:
            continue
        compared += 1
        if bool(carrying_sites(main)) != bool(carrying_sites(rec)):
            flips.append((main, rec))
    left_out = [rec for rec in pick(records, direction=ADJ_INTO_VERB) if rec["offset"] != MAIN_OFFSET
                and (rec["seed"], rec["contrast"], rec["variant"], ADJ_INTO_VERB, MAIN_OFFSET) not in by_key]
    gap, main, other, site = largest
    body = [f"Each grid at {offsets_text(others, 'or')} is compared with the same grid at offset {MAIN_OFFSET}, where both are reported (both directions).",
            f"- Most cells do not move: the largest median change of the mean of M2 at the shared verb (Layers 0 to 2), over the seeds and offsets, is {number(max(medians))}.",
            f"- Some move a lot: the largest change is {number(gap)} ({grid_words(main)}, `{main['direction']}`, {SITE_LABELS[site]}: {number(at_verb(main, 'm2', site))} "
            f"at offset {MAIN_OFFSET}, {number(at_verb(other, 'm2', site))} at offset {other['offset']}).",
            f"- {count_span(changed)} of the {count_span(totals)} shared-verb cells of a seed and offset have another verdict than at offset {MAIN_OFFSET}.",
            f"- Whether an `adj_into_verb` grid carries at the shared verb at some layer is the same as at offset {MAIN_OFFSET} in {compared - len(flips)} of "
            f"{compared} comparisons. The {len(flips)} that differ: "
            + "; ".join(f"{grid_words(rec, True)} ({'gains' if carrying_sites(rec) else 'loses'} it)" for _, rec in flips) + "."]
    if left_out:
        gained = [rec for rec in left_out if carrying_sites(rec)]
        text = (f"- {len(left_out)} `adj_into_verb` grids at {offsets_text(others, 'or')} have no reported grid at offset {MAIN_OFFSET} to be compared with, "
                "so they are not in these counts.")
        if gained:
            text += (f" {len(gained)} of them carry: " + "; ".join(
                f"{grid_words(rec, True)} ({number(max(at_verb(rec, 'm2', site) for site in LAYERS))}, {rec['n_kept']} kept pairs)" for rec in gained) + ".")
        body.append(text)
    shares = {seed: [(sum(bool(carrying_sites(rec)) for rec in grids), len(grids)) for offset in OFFSETS if (grids := pick(records, seed, ADJ_INTO_VERB, offset))]
              for seed in seeds}
    widest = max((seed for seed in seeds if shares[seed]), key=lambda seed: max(a / b for a, b in shares[seed]) - min(a / b for a, b in shares[seed]))
    body.append(f"The seed whose count of carrying `adj_into_verb` grids changes most with the offset is seed {widest}: "
                + ", ".join(f"{a} of {b}" for a, b in shares[widest]) + f" at {offsets_text(OFFSETS)}. The design sets no tolerance for the offsets.")
    shows = [show(main, site, label=f"the cell that moves most, at offset {MAIN_OFFSET}: {grid_words(main)}, {main['direction']}, {SITE_LABELS[site]}"),
             show(other, site, label=f"the same cell at offset {other['offset']}")]
    if left_out and gained:
        best = max(gained, key=lambda rec: max(at_verb(rec, "m2", site) for site in LAYERS))
        shows.append(show(best, max(LAYERS, key=lambda site: at_verb(best, "m2", site)), label=f"a grid that carries and has no offset {MAIN_OFFSET} grid: {grid_words(best, True)}"))
    return {"id": "offsets", "title": "Offsets: most cells do not move, some verdicts do", "body": body, "shows": shows}


def finding_firm(data: Mapping[str, Any]) -> Finding:
    """``adj_into_verb`` at the main offset: the cells whose mean is within two standard errors of the cut-off."""
    records = pick(all_records(data), direction=ADJ_INTO_VERB, offset=MAIN_OFFSET)
    cells = [(at_verb(rec, "m2", site), standard_error(rec, "m2", site, verb_column(rec)), rec, site) for rec in records for site in LAYERS]
    carrying, others = [cell for cell in cells if cell[0] >= CARRIES], [cell for cell in cells if cell[0] < CARRIES]
    soft, soft_below = [cell for cell in carrying if on_cut_off(cell[0], cell[1])], [cell for cell in others if on_cut_off(cell[0], cell[1])]
    alone = [rec for rec in records if carrying_sites(rec)
             and all(on_cut_off(at_verb(rec, "m2", site), standard_error(rec, "m2", site, verb_column(rec))) for site in carrying_sites(rec))]
    body = [f"A verdict is a cut-off on a mean, and some means sit on the cut-off. The standard error of a mean is its standard deviation over the kept pairs "
            f"divided by the square root of their number. In `adj_into_verb` at offset {MAIN_OFFSET}, {len(soft)} of the {len(carrying)} shared-verb cells that carry "
            f"(Layers 0 to 2) have a mean within two standard errors of {CARRIES}, and {len(soft_below)} of the {len(others)} that do not carry are within two "
            "standard errors below it.",
            f"{len(alone)} grids carry at the shared verb through such a cell alone:" if alone else "No grid carries through such a cell alone."]
    shows = []
    for rec in alone:
        for site in carrying_sites(rec):
            column = verb_column(rec)
            body.append(f"- {grid_words(rec)}: {number(at_verb(rec, 'm2', site))} after {SITE_LABELS[site]}, standard error "
                        f"{number(standard_error(rec, 'm2', site, column), 3)}, flip rate {number(rec['flip_rate'][site][column])}.")
            shows.append(show(rec, site))
    body.append("The tooltip of every cell gives its standard error and says when the mean is within two standard errors of a cut-off; so do the labels "
                "under the picture and the section \"What this grid shows\".")
    return {"id": "firm", "title": f"adj_into_verb at offset {MAIN_OFFSET}: {len(soft)} of {len(carrying)} carrying cells sit on the cut-off", "body": body,
            "shows": shows}


def finding_limit(data: Mapping[str, Any]) -> Finding:
    """``verb_into_adj``: the mean of M2 at the shared verb stops near 0.5, and the top prediction is another word."""
    records, other = pick(all_records(data), direction=VERB_INTO_ADJ), ROLES.index("other")
    cells = [(at_verb(rec, "m2", site), rec["flip_rate"][site][verb_column(rec)], rec["roles"]["after"][other][site][verb_column(rec)],
              standard_error(rec, "m2", site, verb_column(rec)), rec, site) for rec in records for site in LAYERS]
    top, flip = max(cells, key=lambda cell: cell[0]), max(cells, key=lambda cell: cell[1])
    body = ["In `verb_into_adj` the swapped verb does not occur in the original, the adjective sentence, so the patch has to bring the identity of that verb as "
            "well as the clause decision. Over the shared-verb cells after Layers 0, 1 and 2 of every reported grid and offset:",
            f"- The largest mean of M2 is {number(top[0])} ({grid_words(top[4], True)}, {SITE_LABELS[top[5]]}).",
            f"- The largest share of the kept pairs of a grid whose top prediction becomes the counterfactual's word, the swapped verb, is "
            f"{number(flip[1])} ({grid_words(flip[4], True)}, {SITE_LABELS[flip[5]]})."]
    for offset in OFFSETS:
        mine = [cell for cell in cells if cell[4]["offset"] == offset and cell[0] >= CARRIES]
        if not mine:
            body.append(f"- At offset {offset} no such cell is at {CARRIES} or more.")
            continue
        per_seed = Counter(cell[4]["seed"] for cell in mine)
        seeds = ", ".join(f"seed {seed}: {per_seed[seed]}" for seed in data["seed_list"])
        soft = sum(on_cut_off(cell[0], cell[3]) for cell in mine)
        body.append(f"- At offset {offset}, {len(mine)} cells are at {CARRIES} or more and so carry by the cut-off ({seeds}). Their means are "
                    f"{span(cell[0] for cell in mine)}, their largest flip rate is {number(max(cell[1] for cell in mine))}, and another word is the top prediction "
                    f"in {span(cell[2] for cell in mine)} of the kept pairs. {soft} of the {len(mine)} are within two standard errors of {CARRIES}.")
    body.append(f"So a cell that carries by the cut-off in this direction should be read as \"the shared verb is no longer preferred\", not as \"the swapped "
                f"verb is written\". The {CARRIES} is an observation, not a bound. This direction does not test whether the translation uses the shared verb's "
                "position, and a cell that does not carry here does not show that it is unused.")
    return {"id": "limit", "title": f"verb_into_adj: M2 at the shared verb stops near {CARRIES} (largest mean {number(top[0])})", "body": body,
            "shows": [show(top[4], top[5], label=f"the largest mean: {grid_words(top[4], True)}, {SITE_LABELS[top[5]]}"),
                      show(flip[4], flip[5], label=f"the largest flip rate: {grid_words(flip[4], True)}, {SITE_LABELS[flip[5]]}")]}


def finding_split(data: Mapping[str, Any]) -> Finding | None:
    """``verb_into_adj``: which of M2's two logits moves when the shared verb is patched (``limit_split.json``)."""
    split = data.get("limit_split")
    if not split or not split.get("rows"):
        return None
    body = [f"An extra check outside the confirmed design (`run_limit_split.py`, offset {split['offset']}, `{split['direction']}`) runs the reported grids "
            "again with the patch at the shared verb and splits M2 into the part of each of its two logits. Means are per grid, ranges over the grids:"]
    for site in split["sites"]:
        rows = [row for row in split["rows"] if row["site"] == site]
        rises = sum(row["d_swapped_mean"] > 0 for row in rows)
        larger = sum(abs(row["part_shared"]) > abs(row["part_swapped"]) for row in rows)
        body.append(f"- After {site} ({len(rows)} grids): the shared verb's logit changes by {span((row['d_shared_mean'] for row in rows), 1, True)}, which gives "
                    f"{span((row['part_shared'] for row in rows), 2, True)} of M2. The swapped verb's logit changes by "
                    f"{span((row['d_swapped_mean'] for row in rows), 1, True)}, which gives {span((row['part_swapped'] for row in rows), 2, True)}; it rises in "
                    f"{rises} of the {len(rows)} grids. The shared verb's part is the larger in absolute value in {larger} of {len(rows)}.")
    body.append("So a patch at the shared verb does move the swapped verb's logit, up or down depending on the grid, and in most grids more of M2 comes from the "
                "shared verb's logit falling than from the swapped verb's logit rising.")
    return {"id": "split", "title": f"verb_into_adj at offset {split['offset']}: most of M2 at the shared verb is the shared verb's logit falling", "body": body,
            "shows": []}


def prefix_checks(data: Mapping[str, Any], direction: str | None = None) -> list[dict[str, Any]]:
    """The extra checks of every seed with at least ``min_kept`` kept pairs (the rule of a reported grid), each with its
    seed as ``seed``; with ``direction``, those of one direction."""
    return [{**one, "seed": seed} for seed in data["seed_list"] if (prefix := data["seeds"][str(seed)]["prefix"])
            for one in prefix["checks"].values() if (direction is None or one["direction"] == direction) and one["n_kept"] >= data["min_kept"]]


def finding_joint(data: Mapping[str, Any]) -> Finding | None:
    """The swapped word and the shared verb patched together (``prefix_check.json``)."""
    prefixes = [data["seeds"][str(seed)]["prefix"] for seed in data["seed_list"] if data["seeds"][str(seed)]["prefix"]]
    if not prefixes:
        return None
    sites = prefixes[0]["joint_sites"]
    body = [f"An extra check outside the confirmed design (`run_prefix_check.py`, offset {prefixes[0]['offset']} only) patches the swapped word and the "
            f"shared verb together, after {names_text(sites, 'or')}, and reads M2:"]
    for direction in DIRECTIONS:
        checks = prefix_checks(data, direction)
        values = [one["m2"]["joint"]["swap_and_verb"][site]["value"]["mean"] for one in checks for site in sites]
        low = sum(value < JOINT_LOW for value in values)
        body.append(f"- `{direction}`: {span(values)} over {len(checks)} checks ({len(values)} cells)"
                    + (f"; {low} of the {len(values)} cells are below {JOINT_LOW}." if low else f"; none is below {JOINT_LOW}."))
    body.append("A value of 1 is the counterfactual's own. The check patches two cells at once, so it is not a cell of the grids above; its numbers per "
                "contrast are in each seed's `prefix_check.md`.")
    return {"id": "joint", "title": "The swapped word and the shared verb patched together", "body": body, "shows": []}


def finding_m1(data: Mapping[str, Any]) -> Finding:
    """M1 at the shared verb after layers 0, 1 and 2, per seed."""
    records, last = pick(all_records(data), m1=True), LAYERS[-1]
    seeds = [seed for seed in data["seed_list"] if pick(records, seed)]
    table = {"head": ["Seed", "Grids", *(f"Shared verb, {SITE_LABELS[site]}" for site in LAYERS)],
             "rows": [[str(seed), str(len(pick(records, seed))), *(span(at_verb(rec, "m1", site) for rec in pick(records, seed)) for site in LAYERS)] for seed in seeds]}
    lowest = {seed: min(at_verb(rec, "m1", last) for rec in pick(records, seed)) for seed in seeds}
    high, low = [seed for seed in seeds if lowest[seed] >= CARRIES], [seed for seed in seeds if lowest[seed] < CARRIES]
    body = ["M1 is read at the shared verb's own position and asks which class of word comes next on the head-initial side. It is reported for C1 to C3 and "
            "their trained versions. Ranges over every reported grid with M1 (both variants, both directions, all three offsets):", table]
    if high:
        body.append(f"After Layer 2, the lowest M1 at the shared verb is {names_text([number(lowest[seed], 4) for seed in high])} in {seeds_text(high)}: a patch "
                    "of that one cell, the shared verb's own position after Layer 2, moves M1 nearly to the counterfactual's value in every grid of these seeds.")
    for seed in low:
        parts = []
        for direction in DIRECTIONS:
            values = [at_verb(rec, "m1", last) for rec in pick(records, seed, direction)]
            parts.append(f"{span(values)} in its {len(values)} `{direction}` grids")
        body.append(f"Seed {seed} is the exception: after Layer 2 its M1 is {' and '.join(parts)}. The grids do not measure where the rest comes from.")
    shows = []
    for seed in low + high[:1]:
        rec = min(pick(records, seed, offset=MAIN_OFFSET) or pick(records, seed), key=lambda rec: at_verb(rec, "m1", last))
        shows.append(show(rec, last, colour="m1", label=f"seed {seed}'s lowest M1 after Layer 2 at offset {rec['offset']}: {rec['contrast']} {rec['variant']}, "
                                                          f"{rec['direction']} ({number(at_verb(rec, 'm1', last))})"))
    title = (f"M1: the shared verb's own position after Layer 2, in {len(high)} of {len(seeds)} seeds" if low
             else "M1: the shared verb's own position after Layer 2, in every seed")
    return {"id": "m1", "title": title, "body": body, "shows": shows}


def same_cell_row(grids: Sequence[Mapping[str, Any]]) -> str:
    """One cell of the table of grids with M1 at least 0.5 and M2 carrying in one shared-verb cell: ``4 of 12 (0 / 4 / 0)``."""
    both = lambda rec, site: at_verb(rec, "m1", site) >= CARRIES and at_verb(rec, "m2", site) >= CARRIES  # noqa: E731
    per = [sum(both(rec, site) for rec in grids) for site in LAYERS]
    return f"{sum(any(both(rec, site) for site in LAYERS) for rec in grids)} of {len(grids)} ({' / '.join(str(count) for count in per)})"


def finding_same_cell(data: Mapping[str, Any]) -> Finding:
    """``adj_into_verb``: grids with a shared-verb cell where M1 is at least 0.5 and M2 carries."""
    records, last = pick(all_records(data), direction=ADJ_INTO_VERB, m1=True), LAYERS[-1]
    seeds = [seed for seed in data["seed_list"] if pick(records, seed)]
    table = {"head": ["Seed", *(f"Offset {offset}" for offset in OFFSETS)],
             "rows": [[str(seed), *(same_cell_row(pick(records, seed, offset=offset)) for offset in OFFSETS)] for seed in seeds]}
    body = [f"The design's table \"How a cell is read\" asks for M1 and M2 in the same cell at the shared verb. The table below counts the `adj_into_verb` "
            f"grids with M1 that have a cell at the shared verb where M1 is at least {CARRIES} and M2 carries, after Layer 0, 1 or 2, and in brackets the "
            "grids with such a cell after Layer 0 / Layer 1 / Layer 2.", table,
            "This shows that the two are at the same position and layer. It does not show that they are one structure: the patch replaces the whole "
            "residual stream of the cell, and the design claims no subspace."]
    split = [seed for seed in seeds if min(at_verb(rec, "m1", last) for rec in pick(records, seed)) >= CARRIES
             and max(at_verb(rec, "m2", last) for rec in pick(all_records(data), seed, ADJ_INTO_VERB)) < PARTIAL]
    if split:
        m1 = min(at_verb(rec, "m1", last) for seed in split for rec in pick(records, seed))
        m2 = max(at_verb(rec, "m2", last) for seed in split for rec in pick(all_records(data), seed, ADJ_INTO_VERB))
        earlier = sum(at_verb(rec, "m2", LAYERS[-2]) >= CARRIES for seed in split for rec in pick(all_records(data), seed, ADJ_INTO_VERB))
        body.append(f"In {seeds_text(split)}, at every offset, a patch at the shared verb after Layer 2 moves M1 (smallest mean {number(m1)}) and not M2 "
                    f"(largest mean {number(m2)}), while after Layer 1 M2 carries in {earlier} of their `adj_into_verb` grids. This does not show that the translation ignores "
                    "the shared verb's position after Layer 2.")
    shows = []
    for seed in seeds:
        found = [(at_verb(rec, "m2", site), rec, site) for rec in pick(records, seed, offset=MAIN_OFFSET) for site in LAYERS
                 if at_verb(rec, "m1", site) >= CARRIES and at_verb(rec, "m2", site) >= CARRIES]
        if found:
            _, rec, site = max(found, key=lambda item: item[0])
            shows.append(show(rec, site, label=f"seed {seed}: {rec['contrast']} {rec['variant']}, {SITE_LABELS[site]} (M2 {number(at_verb(rec, 'm2', site))}, "
                                               f"M1 {number(at_verb(rec, 'm1', site))})"))
    return {"id": "same_cell", "title": "adj_into_verb: M1 and M2 in the same cell, at the same position and layer, not shown to be one structure", "body": body, "shows": shows}


def finding_m0(data: Mapping[str, Any]) -> Finding:
    """The control M0: at the swapped word after layer 0 and at the embedding, and at the shared verb."""
    records = all_records(data)
    after = [rec["m0"]["mean"][1][swap_column(rec)] for rec in records]
    body = [f"M0 is the control: the noun against the adjective at the first head-final word on which the two translations differ. At the swapped word after "
            f"Layer 0 it is {span(after)} over the {len(records)} reported grids: a patch there moves M0 to the counterfactual's value."]
    low = {seed: [rec["m0"]["mean"][0][swap_column(rec)] for rec in pick(records, seed) if rec["m0"]["mean"][0][swap_column(rec)] < M0_NEAR_ONE]
           for seed in data["seed_list"]}
    low = {seed: values for seed, values in low.items() if values}
    if low:
        body.append(f"At the Embedding it is below {M0_NEAR_ONE} in " + " and in ".join(
            f"{len(values)} grids of seed {seed} (lowest {number(min(values))})" for seed, values in low.items())
            + ". The cause is not examined: a patch at the Embedding gives the model an input that neither sentence has, and no run here separates that from "
              "other causes.")
    else:
        body.append(f"At the Embedding it is at least {M0_NEAR_ONE} in every grid.")
    moved = [(abs(rec["m0"]["mean"][site][verb_column(rec)]), rec, site) for rec in records for site in range(len(SITE_LABELS))
             if abs(rec["m0"]["mean"][site][verb_column(rec)]) > M0_QUIET]
    total = len(records) * len(SITE_LABELS)
    body.append(f"At the shared verb its absolute mean is at most {M0_QUIET} in {total - len(moved):,} of {total:,} cells"
                + (". The others: " + "; ".join(f"{grid_words(rec, True)}, `{rec['direction']}`, {SITE_LABELS[site]}: {number(value)}" for value, rec, site in moved) + "."
                   if moved else ".")
                + " So a patch at the shared verb alone does not move M0. That does not show that the position has no part in that choice.")
    shows = [show(rec, site, colour="m0", label=f"M0 at the shared verb: {grid_words(rec, True)}, {SITE_LABELS[site]}") for _, rec, site in moved[:2]]
    if low:
        seed = min(low, key=lambda seed: min(low[seed]))
        rec = min(pick(records, seed), key=lambda rec: rec["m0"]["mean"][0][swap_column(rec)])
        shows.append(show(rec, 0, rec["layout"]["swap"], colour="m0", label=f"the lowest M0 at the Embedding: {grid_words(rec, True)}, {rec['direction']}"))
    return {"id": "m0", "title": f"The control M0 is {span(after)} at the swapped word after Layer 0", "body": body, "shows": shows}


def finding_swap(data: Mapping[str, Any]) -> Finding:
    """M2 at the swapped word after layer 2, and at the positions between the swapped word and the shared verb."""
    records, last = all_records(data), LAYERS[-1]
    main = pick(records, offset=MAIN_OFFSET)
    largest = {seed: max(rec["m2"]["mean"][last][swap_column(rec)] for rec in pick(main, seed)) for seed in data["seed_list"] if pick(main, seed)}
    between = [(abs(rec["m2"]["mean"][site][column]), rec, site, rec["positions"][column]) for rec in records for site in range(len(SITE_LABELS))
               for column in range(swap_column(rec) + 1, verb_column(rec))]
    moved = [cell for cell in between if cell[0] >= BETWEEN_MOVED]
    top = max(between, key=lambda cell: cell[0])
    body = ["The swapped word's column is not a result about the clause decision: a patch there brings the identity of the swapped word as well. "
            f"After Layer 2 at offset {MAIN_OFFSET}, the largest mean of M2 at the swapped word is, seed by seed (both directions): "
            + ", ".join(f"seed {seed}: {number(value)}" for seed, value in largest.items()) + ".",
            f"Between the swapped word and the shared verb both runs hold the same word. Of the {len(between):,} such cells of every reported grid, "
            f"{len(moved)} reach {BETWEEN_MOVED} in absolute value; the largest is {number(top[0])} ({grid_words(top[1], True)}, `{top[1]['direction']}`, "
            f"position {top[3]}, {SITE_LABELS[top[2]]})."]
    seed = max(largest, key=largest.get)
    rec = max(pick(main, seed), key=lambda rec: rec["m2"]["mean"][last][swap_column(rec)])
    return {"id": "swap", "title": "The swapped word's column mixes the clause decision with the word's identity", "body": body,
            "shows": [show(rec, last, rec["layout"]["swap"], label=f"the largest M2 at the swapped word after Layer 2: {grid_words(rec)}, {rec['direction']}"),
                      show(top[1], top[2], top[3], label=f"the largest cell between the two: {grid_words(top[1], True)}, {top[1]['direction']}")]}


def finding_other(data: Mapping[str, Any]) -> Finding:
    """``verb_into_adj`` at the main offset: how often another word is the top prediction at the shared verb, and what it is."""
    records, other = pick(all_records(data), direction=VERB_INTO_ADJ, offset=MAIN_OFFSET), ROLES.index("other")
    seeds = [seed for seed in data["seed_list"] if pick(records, seed)]
    rows = []
    for seed in seeds:
        for site in LAYERS:
            shares = [rec["roles"]["after"][other][site][verb_column(rec)] for rec in pick(records, seed)]
            kinds = {tag: float(np.mean([rec["other_words"]["rates"][t][site][verb_column(rec)] for rec in pick(records, seed)])) for t, tag in enumerate(OTHER_TAGS)}
            most = max(kinds, key=kinds.get)
            rows.append([str(seed), SITE_LABELS[site], number(float(np.mean(shares))), span(shares),
                         f"{TAG_TEXT[most]} ({number(kinds[most])})" if kinds[most] > 0 else "none"])
    body = [f"In `verb_into_adj` at offset {MAIN_OFFSET}, after a patch at the shared verb the top prediction is often neither of the two verbs. Share of the "
            "kept pairs with another word on top, per seed and site, over the reported grids; the last column is the most frequent kind of that word in its "
            "own pair, with its mean share of the kept pairs.",
            {"head": ["Seed", "Site", "Another word, mean over the grids", "Range over the grids", "Most frequent kind"], "rows": rows}]
    counted = {seed: data["seeds"][str(seed)]["other_kinds"] for seed in seeds}
    if all(counted.values()):
        kinds = [kind for kind in KINDS if any(counted[seed][SITE_LABELS[site]]["kinds"].get(kind) for seed in seeds for site in LAYERS)]
        table = {"head": ["Seed", "Site", "Other words", *(kind.capitalize() for kind in kinds)], "rows": []}
        for seed in seeds:
            for site in LAYERS:
                one = counted[seed][SITE_LABELS[site]]
                table["rows"].append([str(seed), SITE_LABELS[site], f"{one['n']:,}",
                                      *(number(one["kinds"].get(kind, 0) / one["n"]) if one["n"] else "none" for kind in kinds)])
        body += ["Its part of speech, counted from the saved top prediction of every kept pair (the `.npz` files) with the lexicon: the number of top "
                 "predictions that are another word, and the share of them per part of speech. Every noun of the pairs is singular, so a plural verb form "
                 "is not a form that either sentence could have at that place; a word in no sentence of the data is in the model's vocabulary and is "
                 "generated by no rule of the grammar.", table]
    else:
        body.append("The part of speech of those words is not stated: the per-pair arrays of at least one seed are not on disk.")
    named = []
    for rec in records:
        for site in LAYERS:
            for word in rec["other_words"]["words"][site][verb_column(rec)]:
                if word["share"] > NAMED_ABOVE:
                    named.append((word["share"], word["word"], word["tag"], rec, site))
    if named:
        best = {}
        for share, word, tag, rec, site in named:
            if (rec["seed"], word) not in best or share > best[(rec["seed"], word)][0]:
                best[(rec["seed"], word)] = (share, tag, rec, site, sum(one[1] == word and one[3]["seed"] == rec["seed"] for one in named))
        parts = [f"seed {seed}: `{word}`, largest share {number(share)} ({rec['contrast']} {rec['variant']}, {SITE_LABELS[site]}; {cells} "
                 f"cell{'s' if cells > 1 else ''}; {TAG_TEXT[tag]})" for (seed, word), (share, tag, rec, site, cells) in sorted(best.items(), key=lambda item: (item[0][0], -item[1][0]))]
        body.append(f"Every pair has its own words, so one word's share of the kept pairs is usually small. The words that are the top prediction of more than "
                    f"{NAMED_ABOVE} of the kept pairs of a cell at the shared verb, each with the kind of word it is in most of the pairs that predict it: "
                    + "; ".join(parts) + ".")
    else:
        body.append(f"No single word is the top prediction of more than {NAMED_ABOVE} of the kept pairs of a cell at the shared verb.")
    shows = []
    if named:
        for seed in sorted({rec["seed"] for *_, rec, _ in named}):
            share, word, _, rec, site = max((one for one in named if one[3]["seed"] == seed), key=lambda one: one[0])
            shows.append(show(rec, site, label=f"seed {seed}: {word} on top in {number(share)} of the kept pairs ({rec['contrast']} {rec['variant']}, {SITE_LABELS[site]})"))
    return {"id": "other", "title": f"verb_into_adj at offset {MAIN_OFFSET}: what the top prediction becomes when it is another word", "body": body, "shows": shows}


def finding_open(data: Mapping[str, Any]) -> Finding:
    """What the grids do not establish. Fixed text: it has no number."""
    body = ["- Components. The grids locate information by position and layer. They do not name the heads or MLPs that write it or read it; that is the "
            "path-patching stage, which has not started.",
            "- Why the seeds differ. Each seed is one checkpoint and the pairs come from one seeded stream. Which difference between the seeds causes the "
            "differences in layer and contrast is not examined.",
            "- Anything from `verb_into_adj` about whether the translation uses the shared verb's position: that direction has the limit described above.",
            "- That a cell which does not carry is unused. A single-cell patch leaves the run in a state the model does not produce by itself.",
            "- Nothing on this page is in the paper."]
    return {"id": "open", "title": "What is not established", "body": body, "shows": []}


def findings(data: Mapping[str, Any]) -> list[Finding]:
    """The findings across the seeds of the page's data, over their reported grids; empty when there is none.

    Examples
    --------
    >>> findings(page_data(Path("no/such/results")))
    []
    """
    if not all_records(data):
        return []
    made = (finding_ran, finding_carries, finding_flip, finding_layer, finding_contrast, finding_offsets, finding_firm, finding_limit, finding_split,
            finding_joint, finding_m1, finding_same_cell, finding_m0, finding_swap, finding_other, finding_open)
    return [finding for make in made if (finding := make(data))]


def redefined(data: Mapping[str, Any]) -> list[Any]:
    """The numbers of the section "Why M2 was redefined": a paragraph and a table, from every seed's extra check.

    Returns
    -------
    list[Any]
        Body items as in a :data:`Finding`: per direction the range, over the seeds' checks, of the relativizer
        measurement (the first design's M2) and of the redefined M2 with the whole head-initial side swapped and with
        only the head-final words already written swapped, and the largest mean of the relativizer measurement in a
        single cell of the reported grids (every site, position and offset); then the same ranges per seed as a
        table. Empty when no seed has an extra check.
    """
    if not prefix_checks(data):
        return []
    value = lambda one, name, which: one[name][which]["value"]["mean"]  # noqa: E731
    cells = (("mrel", "source_swapped"), ("mrel", "words_swapped"), ("m2", "source_swapped"), ("m2", "words_swapped"))
    ranges = {direction: [span(value(one, name, which) for one in prefix_checks(data, direction)) for name, which in cells] for direction in DIRECTIONS}
    forward, backward = ranges[VERB_INTO_ADJ], ranges[ADJ_INTO_VERB]
    offset = next(data["seeds"][str(seed)]["prefix"]["offset"] for seed in data["seed_list"] if data["seeds"][str(seed)]["prefix"])
    single = [max(value for rec in pick(all_records(data), direction=direction) for row in rec["mrel"]["mean"] for value in row) for direction in DIRECTIONS]
    text = (f"The extra check (`run_prefix_check.py`, offset {offset} only, outside the confirmed design) gives the model two hybrid inputs per pair. With the "
            f"whole head-initial side and `<sep>` swapped for the counterfactual's, the relativizer measurement is {forward[0]} in `verb_into_adj` and "
            f"{backward[0]} in `adj_into_verb`. That swap is not an upper bound on a patch of one cell, which leaves the run in a mixed state; in the saved "
            f"grids the largest mean of the relativizer measurement in a single cell is {number(single[0])} in `verb_into_adj` and {number(single[1])} in "
            f"`adj_into_verb` (every reported grid, site, position and offset), so no cell of them brings it near 1. With only the head-final words already "
            f"written swapped, it is {forward[1]} and {backward[1]}: those words decide most of it. The redefined M2 gives {forward[2]} and {backward[2]} with the head-initial side swapped, and {forward[3]} and "
            f"{backward[3]} with the head-final words swapped that the counterfactual has been given at its own M2 position. Ranges are over the checks of "
            f"every seed that have at least {data['min_kept']} kept pairs.")
    table = {"head": ["Seed", "Direction", "Checks", "Relativizer measurement, head-initial side swapped", "Relativizer measurement, head-final words swapped",
                      "M2, head-initial side swapped", "M2, head-final words swapped"], "rows": []}
    for seed in data["seed_list"]:
        for direction in DIRECTIONS:
            checks = [one for one in prefix_checks(data, direction) if one["seed"] == seed]
            if checks:
                table["rows"].append([str(seed), f"`{direction}`", str(len(checks)), *(span(value(one, name, which) for one in checks) for name, which in cells)])
    return [text, table]


# ----------------------------------------------------------------------------------------------------------------------
# the page
# ----------------------------------------------------------------------------------------------------------------------

def inline_html(text: str) -> str:
    """A sentence as HTML: escaped, with the text between backticks as code.

    Examples
    --------
    >>> inline_html("M2 at `<sep>` is 0.5 & more")
    'M2 at <code>&lt;sep&gt;</code> is 0.5 &amp; more'
    """
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text, quote=False))


def table_html(table: Mapping[str, Any]) -> str:
    """A table of a finding as HTML, inside a box that scrolls sideways when the table is wider than the page.

    Examples
    --------
    >>> print(table_html({"head": ["Seed", "Offset 0"], "rows": [["42", "5 of 16"]]}))
    <div class="scroll"><table class="plain">
    <thead><tr><th class="t">Seed</th><th>Offset 0</th></tr></thead>
    <tbody>
    <tr><td class="t">42</td><td>5 of 16</td></tr>
    </tbody>
    </table></div>
    """
    first = ' class="t"'
    cell = lambda tag, i, text: f"<{tag}{first if i == 0 else ''}>{inline_html(text)}</{tag}>"  # noqa: E731
    head = "".join(cell("th", i, text) for i, text in enumerate(table["head"]))
    rows = ["<tr>" + "".join(cell("td", i, text) for i, text in enumerate(row)) + "</tr>" for row in table["rows"]]
    return "\n".join(['<div class="scroll"><table class="plain">', f"<thead><tr>{head}</tr></thead>", "<tbody>", *rows, "</tbody>", "</table></div>"])


def body_html(body: Sequence[Any]) -> list[str]:
    """The items of a body as lines of HTML: paragraphs, list items (collected into lists) and tables.

    Examples
    --------
    >>> body_html(["One.", "- a", "- b", "Two."])
    ['<p>One.</p>', '<ul>', '<li>a</li>', '<li>b</li>', '</ul>', '<p>Two.</p>']
    """
    lines, in_list = [], False
    for item in body:
        is_item = isinstance(item, str) and item.startswith("- ")
        if is_item != in_list:
            lines.append("<ul>" if is_item else "</ul>")
            in_list = is_item
        lines.append(table_html(item) if not isinstance(item, str) else f"<li>{inline_html(item[2:])}</li>" if is_item else f"<p>{inline_html(item)}</p>")
    return lines + ["</ul>"] * in_list


def finding_html(finding: Mapping[str, Any]) -> str:
    """One finding as an ``<article>``: its title, its body, and its controls.

    A control holds a state of the explorer in ``data-show``. The script of the page draws the grid of the pressed
    control under the finding (the first one when the page opens), with a button "Show this in the explorer".

    Examples
    --------
    >>> print(finding_html({"id": "x", "title": "T", "body": ["One.", "- a"], "shows": [{"label": "C1", "state": {"contrast": "C1"}}]}))
    <article class="finding" id="finding-x">
    <h3>T</h3>
    <p>One.</p>
    <ul>
    <li>a</li>
    </ul>
    <div class="shows">
    <span class="showlabel">Show the grid of:</span>
    <button type="button" class="show" data-show="{&quot;contrast&quot;: &quot;C1&quot;}">C1</button>
    </div>
    </article>
    """
    lines = [f'<article class="finding" id="finding-{finding["id"]}">', f"<h3>{inline_html(finding['title'])}</h3>", *body_html(finding["body"])]
    if finding["shows"]:
        lines += ['<div class="shows">', '<span class="showlabel">Show the grid of:</span>']
        lines += [f'<button type="button" class="show" data-show="{html.escape(json.dumps(one["state"]), quote=True)}">{inline_html(one["label"])}</button>'
                  for one in finding["shows"]]
        lines.append("</div>")
    return "\n".join([*lines, "</article>"])


def findings_html(data: Mapping[str, Any]) -> str:
    """The body of the section "Findings across the seeds", or a line that says no grid is on disk."""
    found = findings(data)
    if not found:
        return '<p class="note">No seed has a reported grid on disk, so there is nothing to state here.</p>'
    seeds = data["seed_list"]
    scope = (f"These findings are over {seeds_text(seeds)}, one checkpoint each. Every number below is computed from the saved files when the page is built; "
             "none is typed in. They follow the README's section \"Results\". Under a finding is the grid of one cell that shows it, drawn as in the explorer's "
             "grids; the controls of the finding choose the cell, and \"Show this in the explorer\" opens the full picture on it, with a way back.")
    return "\n".join([f'<p class="note">{html.escape(scope)}</p>', *(finding_html(finding) for finding in found)])


def findings_title(data: Mapping[str, Any]) -> str:
    """The heading of the findings: over how many seeds they are.

    Examples
    --------
    >>> findings_title({"seed_list": [42, 43, 44, 45, 46]}), findings_title({"seed_list": [42]}), findings_title({"seed_list": []})
    ('Findings across the five seeds', 'Findings, one seed', 'Findings')
    """
    count = len(data["seed_list"])
    return "Findings" if not count else "Findings, one seed" if count == 1 else f"Findings across the {COUNT_WORDS.get(count, str(count))} seeds"


def redefined_html(data: Mapping[str, Any]) -> str:
    """The generated part of the section "Why M2 was redefined", or a line that says the extra check has not been run."""
    body = redefined(data)
    if not body:
        return '<p class="note">The extra check (<code>run_prefix_check.py</code>) has not been run for any seed on disk, so its numbers are not stated.</p>'
    return "\n".join(body_html(body))


def expected_grids() -> int:
    """How many grids a full run of one seed has.

    Examples
    --------
    >>> expected_grids()
    96
    """
    return len(CONTRAST_NAMES) * len(VARIANTS) * len(DIRECTIONS) * len(OFFSETS)


def status_text(data: Mapping[str, Any]) -> str:
    """The status beside the title: the seeds and grids on the page, and that nothing is in the paper.

    Examples
    --------
    >>> status_text({"seed_list": [], "seeds": {}, "step": 75000})
    'No seed has been run. Not in the paper.'
    >>> grids = {str(i): {"reported": i > 1} for i in range(96)}
    >>> status_text({"seed_list": [42], "seeds": {"42": {"grids": grids}}, "step": 75000})
    'Seed 42, step 75,000: 96 grids, 94 reported. Not in the paper.'
    >>> status_text({"seed_list": [42, 43], "seeds": {"42": {"grids": grids}, "43": {"grids": {"0": {"reported": True}}}}, "step": 75000})
    'Seeds 42 and 43, step 75,000: 97 grids, 95 reported; seed 43 has 1 of 96 grids. Not in the paper.'
    """
    seeds = data["seed_list"]
    if not seeds:
        return "No seed has been run. Not in the paper."
    grids = [rec for seed in seeds for rec in data["seeds"][str(seed)]["grids"].values()]
    partial = [f"seed {seed} has {len(data['seeds'][str(seed)]['grids'])} of {expected_grids()} grids" for seed in seeds
               if len(data["seeds"][str(seed)]["grids"]) != expected_grids()]
    return (f"{seeds_text(seeds).capitalize()}, step {data['step']:,}: {len(grids)} grids, {sum(rec['reported'] for rec in grids)} reported"
            + "".join("; " + part for part in partial) + ". Not in the paper.")


def data_text(data: Mapping[str, Any]) -> str:
    """The data as the text of a ``<script type="application/json">``: strict JSON with every ``<`` escaped, so that no
    token of the data (``<sep>``) can end or open an element.

    Examples
    --------
    >>> data_text({"tokens": ["<bos>", "dog"], "mean": None})
    '{"tokens":["\\\\u003cbos>","dog"],"mean":null}'
    """
    return json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False).replace("<", "\\u003c")


def page_html(data: Mapping[str, Any], sources: Path = SOURCES) -> str:
    """The page: the template with its style, its script, the data and the generated text in place.

    Parameters
    ----------
    data : Mapping[str, Any]
        :func:`page_data`.
    sources : Path
        The folder of ``template.html``, ``style.css`` and ``page.js``.

    Returns
    -------
    str
        One self-contained HTML document: no other file and no network resource is loaded.

    Raises
    ------
    KeyError
        When the template has a marker this function does not fill.
    """
    script = (sources / "page.js").read_text()
    assert "</script" not in script, "page.js must not contain a closing script tag"
    parts = {"style": (sources / "style.css").read_text(), "script": script, "data": data_text(data), "status": html.escape(status_text(data)),
             "carries": str(CARRIES), "partial": str(PARTIAL), "min_kept": str(MIN_KEPT), "findings": findings_html(data),
             "findings_title": html.escape(findings_title(data)), "redefined": redefined_html(data), "step": f"{STEP:,}",
             "other_share": f"{OTHER_MIN_SHARE:.0%}", "other_words": COUNT_WORDS.get(OTHER_MAX_WORDS, str(OTHER_MAX_WORDS)), "n_pairs": str(N_PAIRS)}
    return MARKER.sub(lambda match: parts[match.group(1)], (sources / "template.html").read_text())


def write_page(results: Path = RESULTS, out: Path = VISUALIZATION) -> Path:
    """Write ``<out>/index.html`` from every seed's folder under ``results``.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = write_page(Path(tmp) / "results", Path(tmp) / "page")
    ...     print(path.name, "No seed has been run" in path.read_text())
    index.html True
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / PAGE_FILE
    path.write_text(page_html(page_data(results)))
    return path
