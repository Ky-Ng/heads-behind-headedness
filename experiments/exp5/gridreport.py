"""What is written about a grid of Experiment 5: its record, its heat map, its per-pair arrays and the seed's summary page.

A *record* is everything a figure or a page needs to show one grid (``closuregrid.ClosureGrid``) without running the
model again, as plain JSON types: the statistics per cell (mean and population standard deviation over the kept pairs
of M2, M1, the control M0 and the relativizer measurement, the raw difference, the roles of the top prediction and
which words it is where it is another word), the verdict of every cell of M2 and M1, the kept count, pair 0's two
sentences and the positions of the layout. :func:`record` builds it from a grid; the heat map (:func:`draw`) and the
summary page (:func:`summary`) are drawn from records alone, so both can be made again from ``grids.json``.

The measurements are defined in ``closuregrid`` (module docstring) and in the README's section "Measurements". M2 is
``logit(swapped verb) - logit(shared verb)`` where the relative clause's noun has just been written; the relativizer
measurement (``mrel``) is the first design's M2 and is written for the record only, without verdicts.

Per seed, ``run_closure_grids.py`` writes ``grids.json`` (:func:`write_grids`: every record of the seed, one line per
grid), one ``<grid>.png`` and one ``<grid>.npz`` per grid (:func:`save_arrays`: the per-pair arrays), and
``summary.md``.

Import-only. In a record every array is a nested list indexed ``[site][position]`` with the sites bottom to top
(``site_labels``) and the patched positions ``1 .. shared verb`` (``positions``); a number that does not exist (a grid
that is not reported, M1 on C4 and C5) is ``null``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.exp5.closuregrid import ClosureGrid
from experiments.exp5.config import (
    CARRIES, CONTRAST_NAMES, DIRECTIONS, M1_NOT_REPORTED, MAIN_OFFSET, MIN_KEPT, OTHER_MAX_WORDS, OTHER_MIN_SHARE, OTHER_TAGS,
    PARTIAL, ROLES, SITE_LABELS, STEP, VARIANTS, VERB_INTO_ADJ, VERDICTS,
)
from experiments.exp5.contrasts import contrast
from grammar.vocab import VOCAB
from residualpatching.heatmap import COLOURS, GREY, PNG_DPI, SPREAD_SHOWN_FROM, WHITE_TEXT_ABOVE, cell_text

Record = dict[str, Any]
"""One grid as JSON types; :func:`record` lists the keys."""

GRIDS_FILE: str = "grids.json"
"""Name of the file of all records of a seed."""

SUMMARY_FILE: str = "summary.md"
"""Name of the summary page of a seed."""

DECIMALS: int = 6
"""Decimals of the statistics in a record."""

CHECK_TOLERANCE: float = 1e-3
"""How far the two values known by construction may be from 0 and from 1 (:func:`check_passes`). They differ from it
by the rounding of float32 logits only, which is of the order of 1e-6."""

SENTENCE_NAMES: Mapping[str, tuple[str, str]] = {DIRECTIONS[0]: ("adjective sentence", "verb sentence"),
                                                 DIRECTIONS[1]: ("verb sentence", "adjective sentence")}
"""Direction -> the names of the original and of the counterfactual."""

CELL_WIDTH: float = 0.8
"""Width in inches of a column of a heat map: room for the longest word of the vocabulary (``understands``) at 7 pt."""

CELL_HEIGHT: float = 0.46
"""Height in inches of a row of a heat map."""

MIN_FIGURE_WIDTH: float = 8.6
"""Narrowest heat map figure, in inches: the title's longest line has to fit."""

CONTROL_WIDTH: float = 0.5
"""Width of a column of the panel of the control M0, as a fraction of :data:`CELL_WIDTH`."""

TITLE_PAD: float = 17.0
"""Distance in points of a panel's title above its heat map: room for the two column names (``swapped word``, ``shared
verb``) under it. Fixed, so that the titles of the panels stand at one height whatever the size of those names."""

BEFORE_SWAP: tuple[str, ...] = ("m2", "m0", "m1", "mrel")
"""The measurements whose cells before the swapped word are checked to be 0, in the order of the columns of
:func:`checks_table`; the key of each in a record's ``checks`` is ``<name>_before_swap``."""

MEASUREMENT_NAMES: Mapping[str, str] = {"m2": "M2", "m0": "M0", "m1": "M1", "mrel": "relativizer measurement"}
"""Key of a measurement in a record -> its name on the summary page."""


def grid_name(contrast_name: str, variant: str, direction: str, offset: int) -> str:
    """The name of a grid: the stem of its files and its key in ``grids.json``.

    Examples
    --------
    >>> grid_name("C1-trained", "det", "adj_into_verb", 50)
    'C1-trained_det_adj_into_verb_offset50'
    """
    return f"{contrast_name}_{variant}_{direction}_offset{offset}"


def order(rec: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Sort key of a record: the contrast in the README's order, then variant, direction and offset.

    Examples
    --------
    >>> order({"contrast": "C1-trained", "variant": "det", "direction": "verb_into_adj", "offset": 50})
    (5, 1, 0, 50)
    """
    return CONTRAST_NAMES.index(rec["contrast"]), VARIANTS.index(rec["variant"]), DIRECTIONS.index(rec["direction"]), int(rec["offset"])


def plain(values: Any, decimals: int | None = DECIMALS) -> Any:
    """An array or a number as JSON types: nested lists of rounded floats, with ``None`` for NaN and infinity.

    Examples
    --------
    >>> plain(np.array([[0.1234567891, np.nan], [1.0, np.inf]]))
    [[0.123457, None], [1.0, None]]
    >>> plain(np.float64(2.5)), plain(float("nan"))
    (2.5, None)
    """
    if isinstance(values, list):
        return [plain(value, decimals) for value in values]
    if isinstance(values, np.ndarray):
        return plain(values.astype(np.float64).tolist(), decimals)
    value = float(values)
    if not math.isfinite(value):
        return None
    return value if decimals is None else round(value, decimals)


def _kept_mean_std(values: np.ndarray, grid: ClosureGrid, exists: bool = True) -> dict[str, float | None]:
    """Mean and population standard deviation of a per-pair value over the kept pairs; ``None`` when the grid is not
    reported or the value does not exist for it."""
    if not (grid.reported and exists):
        return {"mean": None, "std": None}
    kept = np.asarray(values)[grid.keep].astype(np.float64)
    return {"mean": plain(kept.mean()), "std": plain(kept.std())}


def _checks(grid: ClosureGrid) -> dict[str, Any]:
    """The values of a grid that are known by construction, over the kept pairs one by one (not their mean)."""
    out: dict[str, Any] = {**{f"{name}_before_swap": None for name in BEFORE_SWAP}, "m1_last_site_at_verb": None}
    if not grid.reported:
        return out
    before = [p for p, position in enumerate(grid.positions) if position < grid.swap]
    with np.errstate(invalid="ignore"):
        for name in BEFORE_SWAP:
            if name != "m1" or grid.m1_reported:
                out[f"{name}_before_swap"] = plain(np.abs(getattr(grid, name)[grid.keep][:, :, before]).max(), None)
        if grid.m1_reported:
            last = grid.m1[grid.keep][:, len(grid.row_labels) - 1, grid.positions.index(grid.verb)]
            out["m1_last_site_at_verb"] = [plain(last.min(), None), plain(last.max(), None)]
    return out


def _other_words(grid: ClosureGrid) -> dict[str, Any]:
    """The part of a record about the top predictions that are another word (``record`` describes it)."""
    words = [[[{"word": word, "share": plain(share), "tag": tag} for word, share, tag in cell] if grid.reported else None for cell in row]
             for row in grid.other_words]
    return {"min_share": OTHER_MIN_SHARE, "max_words": OTHER_MAX_WORDS, "tags": list(OTHER_TAGS), "rates": plain(grid.tag_rates), "words": words}


def record(grid: ClosureGrid, seed: int) -> Record:
    """Everything a figure or a page shows of one grid, as JSON types.

    Parameters
    ----------
    grid : ClosureGrid
        From ``closuregrid.closure_grid``; reported or not.
    seed : int
        Training seed of the model the grid was run on.

    Returns
    -------
    Record
        - ``name``, ``seed``, ``contrast``, ``variant``, ``direction``, ``offset``; ``figure`` and ``arrays``, the names
          of the grid's PNG and ``.npz`` next to ``grids.json``.
        - ``closes_adjective``, ``closes_verb``, ``note``, ``frame_adjective``, ``frame_verb``, ``skeleton_adjective``,
          ``skeleton_verb``, ``trained_adjective``, ``trained_verb``: the contrast (``contrasts.Contrast``).
        - ``original``, ``counterfactual``: ``"adjective sentence"`` or ``"verb sentence"``.
        - ``n_pairs``, ``n_kept``, ``min_kept``, ``reported``, ``kept_text``, ``n_translated_original``,
          ``n_translated_counterfactual``.
        - ``site_labels`` (5, bottom to top) and ``positions`` (the patched positions): the two axes of every
          ``[site][position]`` list below.
        - ``layout``: ``swap`` and ``verb`` (positions of the swapped word and of the shared verb), ``j``,
          ``n_original`` and ``n_counterfactual`` (head-initial words), ``read`` and ``read_counterfactual`` (the M2
          position of the original and of the counterfactual: the last word of the input is the relative clause's noun
          at both), ``read_m1`` (the shared verb), ``read_m0`` and ``read_m0_counterfactual``, ``read_rel`` and
          ``read_rel_counterfactual`` (the relativizer measurement).
        - ``pair0``: ``kept``; ``original`` and ``counterfactual``, each with ``head_initial``, ``head_final`` and
          ``tokens`` (``<bos> head-initial <sep> head-final``, index = position); ``shared_verb``, ``swapped_verb``,
          ``adjective``, ``noun``, ``relativizer``; ``gold_original`` and ``gold_counterfactual``, the word each
          sentence has next at its M2 position (the shared verb in the adjective sentence, the swapped verb in the
          verb sentence).
        - ``m2``: ``mean``, ``std``, ``verdict`` (``[site][position]``), and ``ld_original`` / ``ld_counterfactual``,
          each ``{"mean", "std"}`` of the unpatched ``LD = logit(swapped verb) - logit(shared verb)``.
        - ``m1``: ``reported``, ``not_reported_because``, ``mean``, ``std``, ``verdict``, ``d_original``,
          ``d_counterfactual``.
        - ``m0``, the control: ``mean``, ``std``, and ``ld_original`` / ``ld_counterfactual`` of the unpatched
          ``LD = logit(noun) - logit(adjective)``. No verdict.
        - ``mrel``, the relativizer measurement (the first design's M2, for the record): ``mean``, ``std``, and
          ``ld_original`` / ``ld_counterfactual`` of the unpatched ``LD = logit(relativizer) - logit(shared verb)``.
          No verdict.
        - ``raw``: the raw difference in the original's favour at ``read``, ``before`` (``{"mean", "std"}``) and
          ``after`` (``{"mean", "std"}`` of ``[site][position]``).
        - ``roles``: ``names`` (``config.ROLES``), ``before`` (``[role]``) and ``after`` (``[role][site][position]``),
          the rates of each role of the top prediction at ``read``; ``flip_rate`` (``[site][position]``) is the rate
          of the counterfactual's gold word.
        - ``other_words``, about the top predictions after the patch that are another word: ``tags``
          (``config.OTHER_TAGS``) and ``rates`` (``[tag][site][position]``, the share of the kept pairs whose top
          prediction is another word with that tag; over the tags they add up to the rate of the role ``other``);
          ``words`` (``[site][position]`` -> the most frequent such words, most frequent first, each ``{"word",
          "share", "tag"}`` with the share of the kept pairs; at most ``max_words``; an empty list where the role
          ``other`` is below ``min_share``; null in a grid that is not reported).
        - ``checks``: ``m2_before_swap``, ``m0_before_swap``, ``m1_before_swap`` and ``mrel_before_swap`` (largest
          absolute value of a kept pair in a cell before the swapped word; 0 by construction) and
          ``m1_last_site_at_verb`` (smallest and largest M1 of a kept pair at the shared verb after the last layer; 1
          by construction).

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> rec = record(blank_grid("C4", "det", "adj_into_verb", offset=50), seed=43)
    >>> rec["name"], rec["original"], rec["reported"], rec["kept_text"]
    ('C4_det_adj_into_verb_offset50', 'verb sentence', False, '0 of 64 pairs translated')
    >>> rec["layout"]  # doctest: +NORMALIZE_WHITESPACE
    {'swap': 7, 'verb': 9, 'j': 4, 'n_original': 10, 'n_counterfactual': 11, 'read': 14, 'read_counterfactual': 16, 'read_m1': 9,
     'read_m0': 13, 'read_m0_counterfactual': 14, 'read_rel': 15, 'read_rel_counterfactual': 16}
    >>> rec["m1"]["reported"], rec["m1"]["not_reported_because"], rec["m2"]["mean"][0][:3], rec["m2"]["verdict"][4][8]
    (False, 'a verb follows the shared verb in both sentences', [None, None, None], 'not reported')
    >>> " ".join(rec["pair0"]["original"]["head_initial"]), rec["pair0"]["gold_original"], rec["pair0"]["gold_counterfactual"], rec["pair0"]["noun"]
    ('this iguana who the dog which kicks tiger touches waits', 'kicks', 'touches', 'tiger')
    >>> sorted(rec["mrel"]), sorted(rec["m0"]), rec["other_words"]["words"][0][0]
    (['ld_counterfactual', 'ld_original', 'mean', 'std'], ['ld_counterfactual', 'ld_original', 'mean', 'std'], None)
    >>> _ = json.dumps(rec, allow_nan=False)  # strict JSON: no NaN
    """
    which, pair = contrast(grid.contrast), grid.pairs[0]
    at, forward = pair.layout, grid.direction == VERB_INTO_ADJ
    name = grid_name(grid.contrast, grid.variant, grid.direction, grid.offset)
    original, counterfactual = pair.original(grid.direction), pair.counterfactual(grid.direction)
    tokens_original, tokens_counterfactual = pair.tokens(grid.direction)
    gold_original, gold_counterfactual = (at.shared_verb, at.swapped_verb) if forward else (at.swapped_verb, at.shared_verb)
    raw_before = grid.raw_before_mean_std

    def unpatched(prefix: str) -> dict[str, Any]:  # the unpatched LD of a logit-difference measurement in both runs
        return {"ld_original": _kept_mean_std(getattr(grid, f"{prefix}_original"), grid),
                "ld_counterfactual": _kept_mean_std(getattr(grid, f"{prefix}_counterfactual"), grid)}

    return {
        "name": name, "seed": seed, "contrast": grid.contrast, "variant": grid.variant, "direction": grid.direction, "offset": grid.offset,
        "figure": f"{name}.png", "arrays": f"{name}.npz",
        "closes_adjective": which.closes_adjective, "closes_verb": which.closes_verb, "note": which.note,
        "frame_adjective": which.frame_adjective, "frame_verb": which.frame_verb,
        "skeleton_adjective": which.skeleton_adjective, "skeleton_verb": which.skeleton_verb,
        "trained_adjective": which.trained_adjective, "trained_verb": which.trained_verb,
        "original": SENTENCE_NAMES[grid.direction][0], "counterfactual": SENTENCE_NAMES[grid.direction][1],
        "n_pairs": grid.n_pairs, "n_kept": grid.n_kept, "min_kept": grid.min_kept, "reported": grid.reported, "kept_text": grid.kept_text,
        "n_translated_original": int(grid.translated_original.sum()), "n_translated_counterfactual": int(grid.translated_counterfactual.sum()),
        "site_labels": list(grid.row_labels), "positions": list(grid.positions),
        "layout": {"swap": grid.swap, "verb": grid.verb, "j": grid.j, "n_original": len(original.head_initial),
                   "n_counterfactual": len(counterfactual.head_initial), "read": grid.read, "read_counterfactual": grid.read_counterfactual,
                   "read_m1": grid.verb, "read_m0": grid.read_m0, "read_m0_counterfactual": grid.read_m0_counterfactual,
                   "read_rel": grid.read_rel, "read_rel_counterfactual": grid.read_rel_counterfactual},
        "pair0": {"kept": bool(grid.keep[0]),
                  "original": {"head_initial": list(original.head_initial), "head_final": list(original.head_final), "tokens": list(tokens_original)},
                  "counterfactual": {"head_initial": list(counterfactual.head_initial), "head_final": list(counterfactual.head_final),
                                     "tokens": list(tokens_counterfactual)},
                  "shared_verb": at.shared_verb, "swapped_verb": at.swapped_verb, "adjective": at.adjective, "noun": at.noun,
                  "relativizer": at.relativizer, "gold_original": gold_original, "gold_counterfactual": gold_counterfactual},
        "m2": {"mean": plain(grid.m2_mean), "std": plain(grid.m2_std), "verdict": grid.m2_verdict.tolist(), **unpatched("ld")},
        "m1": {"reported": grid.m1_reported, "not_reported_because": M1_NOT_REPORTED.get(grid.contrast),
               "mean": plain(grid.m1_mean), "std": plain(grid.m1_std), "verdict": grid.m1_verdict.tolist(),
               "d_original": _kept_mean_std(grid.d_original, grid, grid.m1_reported),
               "d_counterfactual": _kept_mean_std(grid.d_counterfactual, grid, grid.m1_reported)},
        "m0": {"mean": plain(grid.m0_mean), "std": plain(grid.m0_std), **unpatched("ld0")},
        "mrel": {"mean": plain(grid.mrel_mean), "std": plain(grid.mrel_std), **unpatched("ldrel")},
        "raw": {"before": {"mean": plain(raw_before[0]), "std": plain(raw_before[1])},
                "after": {"mean": plain(grid.raw_after_mean), "std": plain(grid.raw_after_std)}},
        "roles": {"names": list(ROLES), "before": plain(grid.role_rates_before), "after": plain(grid.role_rates)},
        "flip_rate": plain(grid.flip_rate),
        "other_words": _other_words(grid),
        "checks": _checks(grid),
    }


def save_arrays(grid: ClosureGrid, path: Path) -> Path:
    """Store the per-pair arrays of a grid, so that any statistic over the pairs can be computed again.

    Parameters
    ----------
    grid : ClosureGrid
    path : Path
        A compressed ``.npz``. Missing parent folders are created.

    Returns
    -------
    Path
        ``path``. Keys: those of ``ClosureGrid.arrays`` (per-pair arrays for every pair, kept or not, with ``keep``
        the mask; floats as float32, the roles and tags as int8, the top predictions ``top_before`` and ``top_after``
        as token ids in int16), ``vocab`` (the word of every token id, to read the top predictions),
        ``tokens_original`` and ``tokens_counterfactual`` (``[pair, position]`` of words, with ``<bos>`` and
        ``<sep>``), ``site_labels``, ``roles`` and ``other_tags`` (the names the role and tag indices stand for), and
        the scalars ``swap``, ``verb``, ``j``, ``read``, ``read_counterfactual``, ``read_m0``,
        ``read_m0_counterfactual``, ``read_rel``, ``read_rel_counterfactual``, ``offset``.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     with np.load(save_arrays(blank_grid("C1", "bare", "verb_into_adj", n_pairs=3), Path(tmp) / "x.npz")) as stored:
    ...         print(stored["m2"].shape, stored["m2"].dtype, stored["tokens_original"].shape, int(stored["read"]), int(stored["read_counterfactual"]))
    ...         print(stored["top_after"].shape, stored["top_after"].dtype, str(stored["vocab"][stored["top_after"][0, 0, 0]]))
    (3, 5, 5) float32 (3, 14) 9 8
    (3, 5, 5) int16 <pad>
    """
    arrays = {}
    for name, values in grid.arrays().items():
        small = np.int8 if name.startswith(("role_", "tag_")) else np.int16 if name.startswith("top_") else None
        arrays[name] = values.astype(np.float32) if values.dtype.kind == "f" else values.astype(small) if small is not None else values
    arrays["tokens_original"], arrays["tokens_counterfactual"] = np.array(grid.tokens_original), np.array(grid.tokens_counterfactual)
    arrays["site_labels"], arrays["roles"], arrays["other_tags"] = np.array(grid.row_labels), np.array(ROLES), np.array(OTHER_TAGS)
    arrays["vocab"] = np.array(VOCAB.tokens)
    for name in ("swap", "verb", "j", "read", "read_counterfactual", "read_m0", "read_m0_counterfactual", "read_rel",
                 "read_rel_counterfactual", "offset"):
        arrays[name] = np.array(getattr(grid, name))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def write_grids(path: Path, seed: int, records: Iterable[Mapping[str, Any]]) -> Path:
    """Write the records of a seed as one JSON file, one line per grid, in the order of :func:`order`.

    Parameters
    ----------
    path : Path
        ``<folder>/grids.json``.
    seed : int
    records : Iterable[Mapping[str, Any]]
        From :func:`record`, all of ``seed``.

    Returns
    -------
    Path
        ``path``. The file is ``{"experiment": "exp5", "seed", "step", "carries", "partial", "min_kept", "roles",
        "site_labels", "grids": {name: record}}``, strict JSON (no NaN). It is written beside ``path`` first
        (``grids.json.tmp``) and moved into place in one step, so a run that stops while writing leaves the earlier
        file whole.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> records = [record(blank_grid("C1", "bare", direction), 42) for direction in ("adj_into_verb", "verb_into_adj")]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = write_grids(Path(tmp) / "grids.json", 42, records)
    ...     print(len(path.read_text().splitlines()), list(read_grids(path, 42)))
    4 ['C1_bare_verb_into_adj_offset0', 'C1_bare_adj_into_verb_offset0']
    """
    records = sorted(records, key=order)
    assert all(rec["seed"] == seed for rec in records), (seed, sorted({rec["seed"] for rec in records}))
    head = {"experiment": "exp5", "seed": seed, "step": STEP, "carries": CARRIES, "partial": PARTIAL, "min_kept": MIN_KEPT,
            "roles": list(ROLES), "site_labels": list(SITE_LABELS)}
    lines = [f"{json.dumps(rec['name'])}: {json.dumps(rec, allow_nan=False)}" for rec in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(head, allow_nan=False)[:-1] + ', "grids": {\n' + ",\n".join(lines) + "\n}}\n")
    partial.replace(path)
    return path


def read_grids(path: Path, seed: int | None = None) -> dict[str, Record]:
    """The records of a ``grids.json``, by name; empty when the file does not exist.

    Parameters
    ----------
    path : Path
    seed : int, optional
        When given, the file must be of this seed.

    Returns
    -------
    dict[str, Record]

    Raises
    ------
    ValueError
        When the file holds the grids of another seed.

    Examples
    --------
    >>> read_grids(Path("no/such/grids.json"))
    {}
    """
    if not path.is_file():
        return {}
    stored = json.loads(path.read_text())
    if seed is not None and stored["seed"] != seed:
        raise ValueError(f"{path} holds the grids of seed {stored['seed']}, not of seed {seed}")
    return stored["grids"]


# ----------------------------------------------------------------------------------------------------------------------
# the heat map
# ----------------------------------------------------------------------------------------------------------------------

def title(rec: Mapping[str, Any]) -> str:
    """The title of a grid's heat map: what was run, how many pairs are kept, where M2 is read in the original, and
    pair 0's two words of M2.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> print(title(record(blank_grid("C4", "bare", "verb_into_adj"), 42)))
    Residual Stream Patching, C4 verb_into_adj, bare, offset 0, seed 42: 0 of 64 pairs translated
    M2 read at position 12 of the original, after the noun "tiger"; pair 0: "kicks" (counterfactual) vs. "touches" (original)
    M1 is not reported: a verb follows the shared verb in both sentences
    """
    pair = rec["pair0"]
    lines = [f"Residual Stream Patching, {rec['contrast']} {rec['direction']}, {rec['variant']}, offset {rec['offset']}, seed {rec['seed']}: "
             f"{rec['kept_text']}",
             f"M2 read at position {rec['layout']['read']} of the original, after the noun \"{pair['noun']}\"; pair 0: "
             f"\"{pair['gold_counterfactual']}\" (counterfactual) vs. \"{pair['gold_original']}\" (original)"]
    if not rec["m1"]["reported"]:
        lines.append(f"M1 is not reported: {rec['m1']['not_reported_because']}")
    return "\n".join(lines)


def panels(rec: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The panels of a grid's heat map as (key of the record, panel title): M2, M1 where the contrast reports it, and
    the control M0, which is drawn smaller.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> panels(record(blank_grid("C1", "bare", "verb_into_adj"), 42))  # doctest: +NORMALIZE_WHITESPACE
    [('m2', 'M2 (primary), read at position 9'), ('m1', 'M1, read at the shared verb (position 5)'),
     ('m0', 'M0 (control), read at position 7')]
    >>> panels(record(blank_grid("C5", "bare", "adj_into_verb"), 42))
    [('m2', 'M2 (primary), read at position 12'), ('m0', 'M0 (control), read at position 11')]
    """
    found = [("m2", f"M2 (primary), read at position {rec['layout']['read']}")]
    if rec["m1"]["reported"]:
        found.append(("m1", f"M1, read at the shared verb (position {rec['layout']['read_m1']})"))
    found.append(("m0", f"M0 (control), read at position {rec['layout']['read_m0']}"))
    return found


def draw(rec: Mapping[str, Any], path: Path) -> Path:
    """Draw the heat map of a grid from its record and save it as a PNG.

    Rows are the five sites, bottom to top; columns are the patched positions 1 to the shared verb, labelled with the
    position and pair 0's word in the original and in the counterfactual. The columns of the swapped word and of the
    shared verb are named above the heat map and their labels are bold. A cell shows the mean of the normalized
    measurement over the kept pairs and, under it, the population standard deviation (where it is at least 0.005).
    The colour is the mean clipped to 0 .. 1 (the palette of ``residualpatching.heatmap``); the printed numbers are
    not clipped. The panels are those of :func:`panels`: M2, M1 where the contrast reports it, and on the right the
    control M0 with columns of half the width, labelled with the position only, and the mean alone in a cell. A grid
    that is not reported has grey panels that state the kept count.

    Parameters
    ----------
    rec : Mapping[str, Any]
        From :func:`record`.
    path : Path
        The PNG. Missing parent folders are created.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     draw(record(blank_grid("C1", "bare", "verb_into_adj"), 42), Path(tmp) / "blank.png").name
    'blank.png'
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    shown, positions = panels(rec), rec["positions"]
    n_sites, n_columns = len(rec["site_labels"]), len(positions)
    swap, verb = positions.index(rec["layout"]["swap"]), positions.index(rec["layout"]["verb"])
    original, counterfactual = rec["pair0"]["original"]["tokens"], rec["pair0"]["counterfactual"]["tokens"]
    cmap = LinearSegmentedColormap.from_list("seq", list(COLOURS))
    ratios = [CONTROL_WIDTH if key == "m0" else 1.0 for key, _ in shown]
    width = max(MIN_FIGURE_WIDTH, sum(ratios) * n_columns * CELL_WIDTH + 1.1 * len(shown) + 1.9)
    fig, axes = plt.subplots(1, len(shown), figsize=(width, n_sites * CELL_HEIGHT + 2.0), squeeze=False, layout="constrained",
                             facecolor="white", gridspec_kw={"width_ratios": ratios})
    for k, (ax, (key, panel_title)) in enumerate(zip(axes[0], shown)):
        control = key == "m0"
        mean = np.array([[np.nan if value is None else value for value in row] for row in rec[key]["mean"]], dtype=float)
        std = np.array([[np.nan if value is None else value for value in row] for row in rec[key]["std"]], dtype=float)
        ax.imshow(np.nan_to_num(mean), cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower")
        if rec["reported"]:
            for site in range(n_sites):
                for column in range(n_columns):
                    value, spread = mean[site, column], std[site, column]
                    if not np.isfinite(value):  # e.g. a pair whose two unpatched values coincide
                        ax.axvspan(column - 0.5, column + 0.5, (site) / n_sites, (site + 1) / n_sites, color=GREY, zorder=2)
                        ax.text(column, site, "–", ha="center", va="center", fontsize=7, color="black", zorder=3)
                        continue
                    colour = "white" if value > WHITE_TEXT_ABOVE else "black"
                    with_spread = bool(spread >= SPREAD_SHOWN_FROM) and not control
                    # origin="lower": +y is up, so the mean moves up to make room for the spread under it
                    ax.text(column, site + 0.12 * with_spread, cell_text(value), ha="center", va="center", fontsize=6 if control else 7,
                            color=colour)
                    if with_spread:
                        ax.text(column, site - 0.2, f"±{spread:.2f}", ha="center", va="center", fontsize=6, color=colour)
        else:
            ax.axvspan(-0.5, n_columns - 0.5, color=GREY, zorder=2)
            ax.text((n_columns - 1) / 2, (n_sites - 1) / 2, "not reported" if control else
                    f"{rec['kept_text']}\nfewer than {rec['min_kept']}: not reported", ha="center", va="center", fontsize=7 if control else 9,
                    color="black", zorder=3, linespacing=1.5)
        ax.set_xlim(-0.5, n_columns - 0.5)
        ax.set_ylim(-0.5, n_sites - 0.5)
        labels = [str(position) if control else f"{position}\n{original[position]}\n{counterfactual[position]}" for position in positions]
        if k == 0:  # the tick on the left edge names the two token lines
            ax.set_xticks([-0.5, *range(n_columns)])
            ax.set_xticklabels([" \nOriginal\nCounterfactual", *labels], fontsize=7)
            ax.get_xticklabels()[0].set_ha("right")
            columns = ax.get_xticklabels()[1:]
        else:
            ax.set_xticks(range(n_columns))
            ax.set_xticklabels(labels, fontsize=7)
            columns = ax.get_xticklabels()
        for column in (swap, verb):
            columns[column].set_fontweight("bold")
        ax.set_yticks(range(n_sites))
        ax.set_yticklabels([] if control else rec["site_labels"], fontsize=8)
        ax.tick_params(length=0)
        marks = ax.secondary_xaxis("top")  # names the two columns the experiment is about
        marks.set_xticks([swap, verb])
        marks.set_xticklabels(["swapped word", "shared verb"], fontsize=6 if control else 7, fontstyle="italic")
        marks.tick_params(length=0, pad=2)
        for edge in (*ax.spines.values(), *marks.spines.values()):
            edge.set_visible(False)
        ax.set_title(panel_title, fontsize=9, color="black", y=1.0, pad=TITLE_PAD)  # a fixed height: the same in every panel
        ax.set_xlabel("Patch Position", fontsize=9, color="black")
        if k == 0:
            ax.set_ylabel("Patch Layer", fontsize=9, color="black")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=axes[0].tolist(), fraction=0.03, pad=0.01,
                       ticks=[0.0, PARTIAL, CARRIES, 1.0])
    bar.ax.set_yticklabels(["0.0 original", f"{PARTIAL} partial", f"{CARRIES} carries", "1.0 counterfactual"], fontsize=7)
    bar.ax.tick_params(length=2)
    bar.set_label("Normalized", fontsize=8, color="black")
    bar.outline.set_visible(False)
    fig.suptitle(title(rec), fontsize=9.5, color="black", linespacing=1.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------------------------------
# the summary page
# ----------------------------------------------------------------------------------------------------------------------

def mean_std_text(mean: float | None, std: float | None, signed: bool = False) -> str:
    """A mean and its standard deviation at two decimals, or a dash for a number that does not exist.

    Examples
    --------
    >>> mean_std_text(0.8251, 0.031), mean_std_text(-0.001, 0.0), mean_std_text(12.5, 1.25, signed=True), mean_std_text(None, None)
    ('0.83 ± 0.03', '0.00 ± 0.00', '+12.50 ± 1.25', '–')
    """
    if mean is None or std is None:
        return "–"
    return (f"{mean:+.2f}" if signed else cell_text(mean)) + f" ± {std:.2f}"


def position_text(rec: Mapping[str, Any], position: int) -> str:
    """A position with its role: ``3 (swapped word)``, ``5 (shared verb)``, ``4``.

    Examples
    --------
    >>> rec = {"layout": {"swap": 3, "verb": 5}}
    >>> [position_text(rec, position) for position in (2, 3, 5)]
    ['2', '3 (swapped word)', '5 (shared verb)']
    """
    at = rec["layout"]
    return f"{position} (swapped word)" if position == at["swap"] else f"{position} (shared verb)" if position == at["verb"] else str(position)


def columns_shown(rec: Mapping[str, Any]) -> list[int]:
    """The indices, into a record's ``positions``, of the columns from the swapped word to the shared verb: the ones
    the tables of the summary page show (every earlier cell is 0 by construction).

    Examples
    --------
    >>> columns_shown({"positions": [1, 2, 3, 4, 5], "layout": {"swap": 3, "verb": 5}})
    [2, 3, 4]
    """
    at = rec["layout"]
    return [p for p, position in enumerate(rec["positions"]) if at["swap"] <= position <= at["verb"]]


def cells_with(rec: Mapping[str, Any], measurement: str, wanted: str) -> list[tuple[int, str, float, float]]:
    """The cells of a measurement with a given verdict, by position and then by site from the bottom.

    Parameters
    ----------
    rec : Mapping[str, Any]
    measurement : str
        ``"m2"`` or ``"m1"``: the two measurements that have verdicts.
    wanted : str
        ``"carries"`` or ``"partial"`` (``config.VERDICTS``).

    Returns
    -------
    list[tuple[int, str, float, float]]
        ``(position, site label, mean, std)``.

    Examples
    --------
    >>> rec = {"site_labels": ["Embedding", "Layer 0"], "positions": [1, 2],
    ...        "m2": {"mean": [[0.0, 1.0], [0.3, 0.9]], "std": [[0.0, 0.0], [0.1, 0.05]], "verdict": [["none", "carries"], ["partial", "carries"]]}}
    >>> cells_with(rec, "m2", "carries"), cells_with(rec, "m2", "partial")
    ([(2, 'Embedding', 1.0, 0.0), (2, 'Layer 0', 0.9, 0.05)], [(1, 'Layer 0', 0.3, 0.1)])
    """
    assert wanted in VERDICTS, wanted
    values = rec[measurement]
    return [(position, label, values["mean"][s][p], values["std"][s][p])
            for p, position in enumerate(rec["positions"]) for s, label in enumerate(rec["site_labels"]) if values["verdict"][s][p] == wanted]


def cells_text(rec: Mapping[str, Any], measurement: str, wanted: str) -> str:
    """:func:`cells_with` as one line, grouped by position; ``none`` when no cell has the verdict.

    Examples
    --------
    >>> rec = {"site_labels": ["Embedding", "Layer 0"], "positions": [1, 2], "layout": {"swap": 1, "verb": 2},
    ...        "m2": {"mean": [[0.0, 1.0], [0.3, 0.9]], "std": [[0.0, 0.0], [0.1, 0.05]], "verdict": [["none", "carries"], ["partial", "carries"]]}}
    >>> cells_text(rec, "m2", "carries"), cells_text(rec, "m2", "partial")
    ('position 2 (shared verb): Embedding 1.00 ± 0.00, Layer 0 0.90 ± 0.05', 'position 1 (swapped word): Layer 0 0.30 ± 0.10')
    >>> cells_text({**rec, "m2": {**rec["m2"], "verdict": [["none"] * 2] * 2}}, "m2", "carries")
    'none'
    """
    by_position: dict[int, list[str]] = {}
    for position, label, mean, std in cells_with(rec, measurement, wanted):
        by_position.setdefault(position, []).append(f"{label} {mean_std_text(mean, std)}")
    return "; ".join(f"position {position_text(rec, position)}: {', '.join(cells)}" for position, cells in by_position.items()) or "none"


def compact_table(rec: Mapping[str, Any]) -> str:
    """The columns of a grid from the swapped word to the shared verb as a Markdown table, one row per site from the top.

    Columns: M2 (mean ± std) at each of those positions; M1 at each of them where it is reported; the control M0 at
    each of them; the flip rate in the shared verb's column.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> print(compact_table(record(blank_grid("C4", "bare", "adj_into_verb"), 42)).splitlines()[0])
    | Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
    """
    at, columns = rec["layout"], columns_shown(rec)
    shared = rec["positions"].index(at["verb"])
    measurements = ["m2"] + (["m1"] if rec["m1"]["reported"] else []) + ["m0"]
    head = ["Site"] + [f"{name.upper()} at {position_text(rec, rec['positions'][p])}" for name in measurements for p in columns]
    head.append(f"Flip rate at {at['verb']}")
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for s in reversed(range(len(rec["site_labels"]))):
        row = [rec["site_labels"][s]] + [mean_std_text(rec[name]["mean"][s][p], rec[name]["std"][s][p]) for name in measurements for p in columns]
        flip = rec["flip_rate"][s][shared]
        row.append("–" if flip is None else f"{flip:.2f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def relativizer_table(rec: Mapping[str, Any]) -> str:
    """The relativizer measurement (the first design's M2) from the swapped word to the shared verb, mean ± std, one
    row per site from the top. For the record: it has no verdict.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> print(relativizer_table(record(blank_grid("C1", "bare", "adj_into_verb"), 42)).splitlines()[0])
    | Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
    """
    columns, values = columns_shown(rec), rec["mrel"]
    head = ["Site"] + [("Relativizer measurement at " if k == 0 else "at ") + position_text(rec, rec["positions"][p]) for k, p in enumerate(columns)]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for s in reversed(range(len(rec["site_labels"]))):
        lines.append("| " + " | ".join([rec["site_labels"][s]] + [mean_std_text(values["mean"][s][p], values["std"][s][p]) for p in columns]) + " |")
    return "\n".join(lines)


ROLE_WORDS: Mapping[str, str] = {"original": "the original's gold word", "counterfactual": "the counterfactual's gold word (the flip rate)",
                                 "other": "another word"}
"""Role of the top prediction (``config.ROLES``) -> how the summary page words it."""
assert tuple(ROLE_WORDS) == ROLES

TAG_WORDS: Mapping[str, str] = {"relativizer": "a relativizer of the original's sentence", "noun": "the noun", "adjective": "the adjective",
                                "other_verb": "another verb of the original's sentence", "absent": "a word absent from the original",
                                "no_role": "another word of the original"}
"""What another word is in its pair (``config.OTHER_TAGS``) -> how the summary page words it."""
assert tuple(TAG_WORDS) == OTHER_TAGS


def rates_text(rates: Sequence[float | None]) -> str:
    """The rates of the roles of the top prediction, in the order of ``config.ROLES``; a dash when they do not exist.

    Examples
    --------
    >>> rates_text([0.5, 0.3, 0.2]), rates_text([None] * 3)
    ('0.50 / 0.30 / 0.20', '–')
    """
    return "–" if any(rate is None for rate in rates) else " / ".join(f"{rate:.2f}" for rate in rates)


def predictions_table(rec: Mapping[str, Any]) -> str:
    """What the two-token metric leaves out, from the swapped word to the shared verb, as a Markdown table with one row
    per site from the top.

    Columns, per patched position: the raw difference in the original's favour at the M2 position after the patch
    (mean ± std over the kept pairs), then the rates of the three roles of the top prediction there after the patch, in
    the order of ``config.ROLES`` (original / counterfactual / other). The second rate is the flip rate.
    :func:`other_words_lines` says which words the third rate is.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> print(predictions_table(record(blank_grid("C1", "bare", "adj_into_verb"), 42)).splitlines()[0])
    | Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
    """
    columns = columns_shown(rec)
    raw, rates = rec["raw"]["after"], rec["roles"]["after"]
    head = ["Site"] + [f"{name} at {position_text(rec, rec['positions'][p])}" for name in ("Raw difference", "Top prediction") for p in columns]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for s in reversed(range(len(rec["site_labels"]))):
        row = ([rec["site_labels"][s]] + [mean_std_text(raw["mean"][s][p], raw["std"][s][p], signed=True) for p in columns]
               + [rates_text([of_role[s][p] for of_role in rates]) for p in columns])
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def other_words_lines(rec: Mapping[str, Any]) -> list[str]:
    """The cells, from the swapped word to the shared verb, where another word is the top prediction of at least
    ``min_share`` of the kept pairs: one line per cell, by position and then by site from the top.

    A line gives the rate of the role ``other``, what those words are in their pairs (the tags of
    ``config.OTHER_TAGS`` with their shares of the kept pairs, largest first) and the most frequent words with their
    shares, each followed by its tag when the cell has more than one. The words of a pair are its own, so the share
    of one word is small; the tags add the pairs up.

    Examples
    --------
    >>> rec = {"site_labels": ["Embedding", "Layer 0"], "positions": [1, 2], "layout": {"swap": 1, "verb": 2},
    ...        "roles": {"after": [[[1.0, 0.5], [1.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.5], [0.0, 0.0]]]},
    ...        "other_words": {"tags": ["noun", "absent"], "rates": [[[0.0, 0.125], [0.0, 0.0]], [[0.0, 0.375], [0.0, 0.0]]],
    ...                        "words": [[[], [{"word": "naps", "share": 0.25, "tag": "absent"}, {"word": "dog", "share": 0.125, "tag": "noun"}]], [[], []]]}}
    >>> other_words_lines(rec)
    ['- Embedding at 2 (shared verb), 0.50: a word absent from the original 0.38, the noun 0.12. Most frequent: `naps` 0.25 (a word absent from the original), `dog` 0.12 (the noun).']
    """
    found, other = [], rec["other_words"]
    for p in columns_shown(rec):
        for s in reversed(range(len(rec["site_labels"]))):
            words = other["words"][s][p]
            if not words:
                continue
            by_tag = sorted(((rates[s][p], tag) for tag, rates in zip(other["tags"], other["rates"]) if rates[s][p]), key=lambda item: -item[0])
            found.append(f"- {rec['site_labels'][s]} at {position_text(rec, rec['positions'][p])}, {rec['roles']['after'][-1][s][p]:.2f}: "
                         + ", ".join(f"{TAG_WORDS[tag]} {rate:.2f}" for rate, tag in by_tag) + ". Most frequent: "
                         + ", ".join(f"`{word['word']}` {word['share']:.2f}" + (f" ({TAG_WORDS[word['tag']]})" if len(by_tag) > 1 else "")
                                     for word in words) + ".")
    return found


LIMIT: str = ("In `verb_into_adj` the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the "
              "clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared "
              "verb's position unused")
"""The known limit of M2, as the summary page states it (without a full stop). It states what follows from the design
and no number: how far M2 at the shared verb gets in ``verb_into_adj`` is a result (the README's section "Results")."""


def grid_section(rec: Mapping[str, Any]) -> str:
    """The section of one grid on the summary page: kept pairs, pair 0, the unpatched values, the cells that carry and
    the partial cells of M2 and M1, the table of M2, M1 and M0 (:func:`compact_table`), the table of the raw difference
    and of the top prediction after the patch with the other words named, the relativizer measurement in one table
    without verdicts, and the heat map.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> print(grid_section(record(blank_grid("C5", "bare", "verb_into_adj"), 45)))
    #### C5, bare, verb_into_adj
    <BLANKLINE>
    Not reported: 0 of 64 pairs translated (original 0, counterfactual 0), fewer than 16.
    <BLANKLINE>
    ![C5_bare_verb_into_adj_offset0](C5_bare_verb_into_adj_offset0.png)
    """
    out = [f"#### {rec['contrast']}, {rec['variant']}, {rec['direction']}", ""]
    counts = f"{rec['kept_text']} (original {rec['n_translated_original']}, counterfactual {rec['n_translated_counterfactual']})"
    if not rec["reported"]:
        return "\n".join(out + [f"Not reported: {counts}, fewer than {rec['min_kept']}.", "", f"![{rec['name']}]({rec['figure']})"])
    at, pair, m2, m1, m0, mrel = rec["layout"], rec["pair0"], rec["m2"], rec["m1"], rec["m0"], rec["mrel"]
    role_names = " / ".join(rec["roles"]["names"])

    def sentence(which: str) -> str:
        return f"`{' '.join(pair[which]['head_initial'])}` -> `{' '.join(pair[which]['head_final'])}`"

    out += [f"- Kept: {counts}.",
            f"- Pair 0, original ({rec['original']}): {sentence('original')}.",
            f"- Pair 0, counterfactual ({rec['counterfactual']}): {sentence('counterfactual')}.",
            f"- M2 is read at position {at['read']} of the original, where the noun (`{pair['noun']}` in pair 0) has just been written (the "
            f"counterfactual's own value at its position {at['read_counterfactual']}). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: "
            f"{mean_std_text(**m2['ld_original'], signed=True)} in the original, {mean_std_text(**m2['ld_counterfactual'], signed=True)} in the "
            f"counterfactual. Unpatched raw difference in the original's favour: {mean_std_text(**rec['raw']['before'], signed=True)}. Unpatched "
            f"top prediction at that position ({role_names}): {rates_text(rec['roles']['before'])}."]
    if rec["direction"] == VERB_INTO_ADJ:
        out.append(f"- {LIMIT.replace('In `verb_into_adj` the', 'In this direction the')}.")
    out += [f"- M2 carries (mean at least {CARRIES}): {cells_text(rec, 'm2', VERDICTS[0])}.",
            f"- M2 partial (mean at least {PARTIAL}, below {CARRIES}): {cells_text(rec, 'm2', VERDICTS[1])}."]
    if m1["reported"]:
        out += [f"- M1 is read at position {at['read_m1']}. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: "
                f"{mean_std_text(**m1['d_original'], signed=True)} in the original, {mean_std_text(**m1['d_counterfactual'], signed=True)} in the "
                "counterfactual.",
                f"- M1 carries: {cells_text(rec, 'm1', VERDICTS[0])}.",
                f"- M1 partial: {cells_text(rec, 'm1', VERDICTS[1])}."]
    else:
        out.append(f"- M1 is not reported: {m1['not_reported_because']}.".replace("<sep>", "`<sep>`"))
    out.append(f"- M0, the control, is read at position {at['read_m0']} of the original (the counterfactual's own value at its position "
               f"{at['read_m0_counterfactual']}). Unpatched `LD = logit(noun) - logit(adjective)`: "
               f"{mean_std_text(**m0['ld_original'], signed=True)} in the original, {mean_std_text(**m0['ld_counterfactual'], signed=True)} in the "
               "counterfactual.")
    others = other_words_lines(rec)
    out += ["", compact_table(rec), "",
            f"After the patch, at position {at['read']} of the original: the raw difference in the original's favour (mean ± std), and the rates "
            f"of the top prediction ({role_names}).", "",
            predictions_table(rec), "",
            f"Cells where another word is the top prediction of at least {rec['other_words']['min_share']:.0%} of the kept pairs, with what "
            "those words are in their pairs (shares of the kept pairs) and the most frequent ones:" + ("" if others else " none."), ""]
    out += [*others, ""] if others else []
    out += [f"The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position {at['read_rel']} of the "
            f"original (the counterfactual's own value at its position {at['read_rel_counterfactual']}). Unpatched "
            f"`LD = logit(relativizer) - logit(shared verb)`: {mean_std_text(**mrel['ld_original'], signed=True)} in the original, "
            f"{mean_std_text(**mrel['ld_counterfactual'], signed=True)} in the counterfactual.", "",
            relativizer_table(rec), "", f"![{rec['name']}]({rec['figure']})"]
    return "\n".join(out)


def largest_difference(rec: Mapping[str, Any], main: Mapping[str, Any], measurement: str) -> tuple[float, str, int] | None:
    """The largest absolute cell-wise difference of a measurement's means between a grid and the grid at the main offset.

    Parameters
    ----------
    rec, main : Mapping[str, Any]
        Records of one contrast, variant and direction at two offsets.
    measurement : str
        ``"m2"`` or ``"m1"``.

    Returns
    -------
    tuple[float, str, int] or None
        ``(difference, site label, position)`` of the cell where it is largest; None when one of the two grids does
        not report the measurement.

    Examples
    --------
    >>> main = {"site_labels": ["Embedding", "Layer 0"], "positions": [1, 2], "m2": {"mean": [[0.0, 1.0], [0.3, 0.9]]}}
    >>> other = {**main, "m2": {"mean": [[0.0, 1.0], [0.3, 0.83]]}}
    >>> largest_difference(other, main, "m2")
    (0.07, 'Layer 0', 2)
    >>> largest_difference({**main, "m2": {"mean": [[None, None], [None, None]]}}, main, "m2") is None
    True
    """
    assert rec["positions"] == main["positions"] and rec["site_labels"] == main["site_labels"]
    best: tuple[float, str, int] | None = None
    for s, label in enumerate(main["site_labels"]):
        for p, position in enumerate(main["positions"]):
            a, b = rec[measurement]["mean"][s][p], main[measurement]["mean"][s][p]
            if a is None or b is None:
                return None
            if best is None or abs(a - b) > best[0]:
                best = (round(abs(a - b), DECIMALS), label, position)
    return best


def offsets_table(records: Sequence[Mapping[str, Any]], main_offset: int = MAIN_OFFSET) -> str:
    """Per contrast, variant and direction, the largest cell-wise difference of every other offset from the main offset.

    Parameters
    ----------
    records : Sequence[Mapping[str, Any]]
        Any records of one seed.
    main_offset : int

    Returns
    -------
    str
        A Markdown table with, per other offset, the kept pairs and the largest difference of M2 and of M1 with the
        cell where it is; a dash where one of the two grids does not report the measurement. A sentence when no grid
        was run at another offset.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> print(offsets_table([record(blank_grid("C1", "bare", "verb_into_adj", offset), 42) for offset in (0, 50)]))
    | Grid | Kept at offset 0 | Kept at offset 50 | M2, offset 50 | M1, offset 50 |
    |---|---|---|---|---|
    | C1, bare, verb_into_adj | 0/64 | 0/64 | – | – |
    """
    records = sorted(records, key=order)
    others = sorted({rec["offset"] for rec in records} - {main_offset})
    mains = {order(rec)[:3]: rec for rec in records if rec["offset"] == main_offset}
    by_key = {order(rec): rec for rec in records}
    if not others or not mains:
        return f"No grid was run at both offset {main_offset} and another offset."

    def difference(rec: Mapping[str, Any] | None, main: Mapping[str, Any], measurement: str) -> str:
        found = None if rec is None else largest_difference(rec, main, measurement)
        return "–" if found is None else f"{found[0]:.3f} ({found[1]}, position {found[2]})"

    def kept(rec: Mapping[str, Any] | None) -> str:
        return "not run" if rec is None else f"{rec['n_kept']}/{rec['n_pairs']}"

    head = (["Grid", f"Kept at offset {main_offset}"] + [f"Kept at offset {offset}" for offset in others]
            + [f"{name}, offset {offset}" for name in ("M2", "M1") for offset in others])
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for key, main in mains.items():
        at_offset = [by_key.get((*key, offset)) for offset in others]
        row = ([f"{main['contrast']}, {main['variant']}, {main['direction']}", kept(main)] + [kept(rec) for rec in at_offset]
               + [difference(rec, main, name) for name in ("m2", "m1") for rec in at_offset])
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def check_passes(rec: Mapping[str, Any], tolerance: float = CHECK_TOLERANCE) -> bool | None:
    """Whether a grid has the values it must have by construction.

    Before the swapped word the two runs are identical, so every cell there is 0: M2, M0, the relativizer measurement,
    and M1 where reported. After the last layer the logits at the shared verb are the counterfactual's, so M1 there
    is 1.

    Returns
    -------
    bool or None
        None for a grid that is not reported (nothing to check).

    Examples
    --------
    >>> zero = {"m2_before_swap": 1e-6, "m0_before_swap": 0.0, "m1_before_swap": 2e-6, "mrel_before_swap": 0.0}
    >>> rec = {"reported": True, "m1": {"reported": True}, "checks": {**zero, "m1_last_site_at_verb": [0.99999, 1.00001]}}
    >>> check_passes(rec), check_passes({**rec, "checks": {**rec["checks"], "m1_last_site_at_verb": [0.4, 1.0]}}), check_passes({**rec, "reported": False})
    (True, False, None)
    >>> check_passes({**rec, "checks": {**rec["checks"], "m0_before_swap": 0.01}}), check_passes({**rec, "checks": {**rec["checks"], "mrel_before_swap": None}})
    (False, False)
    >>> check_passes({"reported": True, "m1": {"reported": False}, "checks": {**zero, "m1_before_swap": None, "m1_last_site_at_verb": None}})
    True
    """
    if not rec["reported"]:
        return None
    checks = rec["checks"]
    values = [checks[f"{name}_before_swap"] for name in BEFORE_SWAP if name != "m1"]
    if rec["m1"]["reported"]:
        last = checks["m1_last_site_at_verb"] or [None, None]
        values += [checks["m1_before_swap"], None if last[0] is None else last[0] - 1.0, None if last[1] is None else last[1] - 1.0]
    return all(value is not None and abs(value) <= tolerance for value in values)


def checks_table(records: Sequence[Mapping[str, Any]], tolerance: float = CHECK_TOLERANCE) -> str:
    """The two construction checks of every grid, with a first line that says whether all reported grids pass.

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> print(checks_table([record(blank_grid("C1", "bare", "verb_into_adj"), 42)]))  # doctest: +NORMALIZE_WHITESPACE
    0 of 1 grids are reported; all of them pass both checks (tolerance 0.001).
    <BLANKLINE>
    | Grid | Largest absolute M2 before the swapped word | Largest absolute M0 before the swapped word | Largest absolute M1 before the swapped word
    | Largest absolute relativizer measurement before the swapped word | M1 at the shared verb after Layer 3, smallest to largest | Passes |
    |---|---|---|---|---|---|---|
    | C1, bare, verb_into_adj, offset 0 | – | – | – | – | – | not reported |
    """
    records = sorted(records, key=order)

    def number(value: float | None) -> str:
        return "–" if value is None else f"{value:.2e}"

    failed, lines = [], []
    for rec in records:
        checks, passes = rec["checks"], check_passes(rec, tolerance)
        last = checks["m1_last_site_at_verb"]
        if passes is False:
            failed.append(rec["name"])
        lines.append(f"| {rec['contrast']}, {rec['variant']}, {rec['direction']}, offset {rec['offset']} | "
                     + " | ".join(number(checks[f"{name}_before_swap"]) for name in BEFORE_SWAP)
                     + f" | {'–' if last is None else ' to '.join('–' if v is None else f'{v:.6f}' for v in last)} | "
                     f"{'not reported' if passes is None else 'yes' if passes else '**NO**'} |")
    reported = sum(rec["reported"] for rec in records)
    verdict = (f"all of them pass both checks (tolerance {tolerance})" if not failed
               else f"**{len(failed)} fail a check** (tolerance {tolerance}): " + ", ".join(failed))
    top = records[0]["site_labels"][-1] if records else SITE_LABELS[-1]
    head = (["Grid"] + [f"Largest absolute {MEASUREMENT_NAMES[name]} before the swapped word" for name in BEFORE_SWAP]
            + [f"M1 at the shared verb after {top}, smallest to largest", "Passes"])
    return "\n".join([f"{reported} of {len(records)} grids are reported; {verdict}.", "", "| " + " | ".join(head) + " |",
                      "|---" * len(head) + "|", *lines])


def summary(records: Iterable[Mapping[str, Any]], seed: int, main_offset: int = MAIN_OFFSET) -> str:
    """The summary page of a seed, from its records.

    Parameters
    ----------
    records : Iterable[Mapping[str, Any]]
        From :func:`record` or :func:`read_grids`, all of ``seed``; any subset of the grids.
    seed : int
    main_offset : int
        The offset whose grids are described one by one.

    Returns
    -------
    str
        Markdown: what the measurements are; per grid at ``main_offset`` a section (:func:`grid_section`, with
        :func:`compact_table`, :func:`predictions_table`, :func:`other_words_lines` and :func:`relativizer_table`),
        grouped by contrast; then the other offsets against the main one (:func:`offsets_table`); then the two
        construction checks (:func:`checks_table`).

    Examples
    --------
    >>> from experiments.exp5.closuregrid import blank_grid
    >>> text = summary([record(blank_grid("C1", "bare", "verb_into_adj", offset), 42) for offset in (0, 50)], 42)
    >>> [line for line in text.splitlines() if line.startswith("#")]  # doctest: +NORMALIZE_WHITESPACE
    ['# Experiment 5, seed 42: residual-stream grids', '## Grids at offset 0', '### C1: the shared verb closes relative clause 1 / matrix clause',
     '#### C1, bare, verb_into_adj', '## Other offsets against offset 0', '## Construction checks']
    """
    records = sorted(records, key=order)
    assert all(rec["seed"] == seed for rec in records), (seed, sorted({rec["seed"] for rec in records}))
    mains = [rec for rec in records if rec["offset"] == main_offset]
    blank = [rec for rec in mains if not rec["reported"]]
    out = [f"# Experiment 5, seed {seed}: residual-stream grids", "",
           f"Written by `run_closure_grids.py` from `{GRIDS_FILE}` ({len(records)} grids, step {STEP:,}). The residual stream of the "
           "counterfactual run is written into the original run at one head-initial position (1 to the shared verb) and one of five sites. "
           "A cell is the mean ± population standard deviation, over the kept pairs, of the normalized measurement: 0 = the original's value, "
           "1 = the counterfactual's. A pair is kept when the model translates both of its sentences at the offset of the run; a grid with "
           f"fewer than {MIN_KEPT} kept pairs is not reported.", "",
           "- **M2**, the primary measurement: the normalized `LD = logit(swapped verb) - logit(shared verb)`, read where the relative clause's "
           "noun has just been written and its verb comes next. That is the position that predicts the shared verb in the adjective sentence "
           "and the one that predicts the swapped verb in the verb sentence, so the two sentences are aligned by the noun. The patched run and "
           "the original are read at the original's position, the counterfactual at its own. A cell carries at a mean of at least "
           f"{CARRIES} and is partial from {PARTIAL}. {LIMIT}; `adj_into_verb`, where both verbs are in the original, is the cleaner direction "
           "for the shared verb's column. The swapped word's own column mixes the clause decision with the identity of the swapped word.",
           "- **The raw difference** is `logit(the original's gold word) - logit(the counterfactual's gold word)` at the M2 position, positive "
           "when unpatched. The gold word is the shared verb in the adjective sentence and the swapped verb in the verb sentence.",
           "- **The top prediction** at the M2 position is given as the fractions of the kept pairs for which it is "
           + ", ".join(ROLE_WORDS[role] for role in ROLES[:-1]) + f" and {ROLE_WORDS[ROLES[-1]]}. Where another word is the top prediction of "
           f"at least {OTHER_MIN_SHARE:.0%} of the kept pairs, the page says what those words are in their pairs ("
           + ", ".join(TAG_WORDS[tag] for tag in OTHER_TAGS) + f") and names the {OTHER_MAX_WORDS} most frequent. The shares per kind of word "
           "count each pair with what the word is in that pair; a named word has the kind it is in most of the pairs that predict it.",
           "- **M1**: the normalized `log P(verb) - log P(Det, Adj, N)` of the next word at the shared verb, with the same cut-offs.",
           "- **M0**, a control that the patch works: the normalized `LD = logit(noun) - logit(adjective)` where the first head-final word "
           "on which the two translations differ is predicted. It is expected near 1 at the swapped word at the Embedding and after Layer 0, "
           "and near 0 at the shared verb at every site; at the swapped word it falls in the upper layers and is 0 after Layer 3 by "
           "construction. It has no part in the reading of the shared verb.",
           "- **The relativizer measurement**, the first design's M2, for the record only and without verdicts: the normalized "
           "`LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted in both sentences. At that position the two "
           "sentences have already been given different head-final words, so no head-initial patch can bring it near 1.", "",
           f"## Grids at offset {main_offset}", ""]
    if not mains:
        out += [f"No grid was run at offset {main_offset}.", ""]
    else:
        out += [f"{len(mains) - len(blank)} of {len(mains)} grids are reported."
                + ("" if not blank else " Not reported: " + "; ".join(f"{rec['contrast']} {rec['variant']} {rec['direction']} ({rec['kept_text']})"
                                                                     for rec in blank) + "."), ""]
    for name in CONTRAST_NAMES:
        of_contrast = [rec for rec in mains if rec["contrast"] == name]
        if not of_contrast:
            continue
        first = of_contrast[0]
        out += [f"### {name}: the shared verb closes {first['closes_adjective']} / {first['closes_verb']}"
                + (f"; {first['note']}" if first["note"] else ""), "",
                f"Adjective sentence {first['frame_adjective']} `{first['skeleton_adjective']}` with an adjective, verb sentence "
                f"{first['frame_verb']} `{first['skeleton_verb']}`.", ""]
        for rec in of_contrast:
            out += [grid_section(rec), ""]
    out += [f"## Other offsets against offset {main_offset}", "",
            f"Largest absolute difference, over all cells, between the mean at the offset and the mean at offset {main_offset}, with the cell "
            "where it is.", "", offsets_table(records, main_offset), "",
            "## Construction checks", "",
            "Before the swapped word the two runs are identical, so every cell there must be 0, for M2, M0, M1 and the relativizer "
            "measurement. After the last layer the logits at the shared verb are the counterfactual's, so M1 there must be 1. Both are taken "
            "over the kept pairs one by one, not over their mean.", "",
            checks_table(records), ""]
    return "\n".join(out)
