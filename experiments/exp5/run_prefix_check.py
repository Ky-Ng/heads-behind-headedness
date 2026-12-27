"""Extra check, added after the seed 42 grids; not part of the confirmed design and not in the paper.

A head-final measurement is read after head-final words that the input already holds. This script measures how much
of a measurement those words decide and how much the head-initial side decides, with two hybrid inputs per pair, read
at their last position:

- **source swapped**: the counterfactual's head-initial words and ``<sep>``, then the original's head-final words up
  to the reading position. This is the measurement when the whole head-initial side is the counterfactual's. It is not
  an upper bound on single cells: a patch of one cell leaves the run in a mixed state and can overshoot it.
- **head-final words swapped**: the original's head-initial words and ``<sep>``, then the counterfactual's head-final
  words up to its own reading position.

It does so for two measurements (``closuregrid`` defines both):

- **M2**, ``LD = logit(swapped verb) - logit(shared verb)`` where the relative clause's noun has just been written.
  The head-final words up to that position end with the noun in both sentences (``zany dog`` in the adjective
  sentence, ``dog`` in the verb sentence of C1).
- **the relativizer measurement** (``mrel``), the first design's M2: ``LD = logit(relativizer) - logit(shared verb)``
  where head-final word ``j`` is predicted. The ``j`` words before it already differ between the two sentences
  (``zany dog`` against ``dog kicks`` in C1), which is why it was replaced.

It also patches the swapped word and the shared verb together, and every position from 1 to the shared verb together,
after layer 0 and after layer 1. Every value is normalized as in the grids, ``(LD - LD_original) / (LD_counterfactual -
LD_original)``; kept pairs are the grid's.

Run from the repository root::

    uv run python experiments/exp5/run_prefix_check.py --seed 42

It writes ``results/seed<seed>/prefix_check.md`` and, beside it, ``prefix_check.json``: the same numbers unrounded, the
rates of all three roles of the top prediction (``config.ROLES``), and pair 0's hybrid inputs as words.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "src")]

from experiments.exp5.closuregrid import encode, load_seed, logit_difference, token_ids, translated  # noqa: E402
from experiments.exp5.config import CONTRAST_NAMES, DIRECTIONS, ROLES, SITE_LABELS, VARIANTS, VERB_INTO_ADJ  # noqa: E402
from experiments.exp5.pairs import sample_pairs  # noqa: E402
from grammar.vocab import VOCAB  # noqa: E402
from residualpatching.model import position_ids  # noqa: E402
from residualpatching.sites import residual_sites  # noqa: E402

HEADER = ("| Contrast | Variant | Direction | Kept | Source swapped | top | Head-final words swapped | top "
          "| Swapped word + shared verb, layer 0 | layer 1 | Positions 1 to shared verb, layer 0 | layer 1 |")

JSON_FILE: str = "prefix_check.json"
"""Name of the file of the unrounded numbers, beside the page."""

MEASUREMENTS: tuple[str, ...] = ("m2", "mrel")
"""The measurements of the check, by their key in a check: M2 and the relativizer measurement."""

MEASUREMENT_TITLES: dict[str, str] = {"m2": "M2", "mrel": "The relativizer measurement (the first design's M2, for the record)"}
"""Key of a measurement -> the heading of its table on the page."""

JOINT_SITES: tuple[str, ...] = SITE_LABELS[1:3]
"""The sites of the joint patches: after layer 0 and after layer 1."""

JOINT_PATCHES: tuple[str, ...] = ("swap_and_verb", "all_positions")
"""The joint patches, in the order of the page's columns: the swapped word and the shared verb together; every position
from 1 to the shared verb together."""

Check = dict[str, Any]
"""The numbers of one contrast, variant and direction as JSON types; :func:`check` lists the keys."""


def finite(value: float) -> float | None:
    """A number for the JSON file: ``None`` when it does not exist (the mean over no kept pair).

    Examples
    --------
    >>> finite(np.float32(0.5)), finite(float("nan"))
    (0.5, None)
    """
    return float(value) if math.isfinite(value) else None


def check_name(contrast_name: str, variant: str, direction: str) -> str:
    """The key of a check in ``prefix_check.json``: a grid's name without its offset (the check is at offset 0).

    Examples
    --------
    >>> check_name("C1-trained", "det", "adj_into_verb")
    'C1-trained_det_adj_into_verb'
    """
    return f"{contrast_name}_{variant}_{direction}"


def cell(ld: np.ndarray, ld_original: np.ndarray, ld_counterfactual: np.ndarray, top: np.ndarray, gold_original: np.ndarray,
         gold_counterfactual: np.ndarray, keep: np.ndarray) -> Check:
    """One number of a check: the normalized measurement and the roles of the top prediction, over the kept pairs.

    Parameters
    ----------
    ld, ld_original, ld_counterfactual : np.ndarray
        ``[pair]``: the logit difference of the run, of the unpatched original and of the unpatched counterfactual.
    top, gold_original, gold_counterfactual : np.ndarray
        ``[pair]`` token ids: the top prediction of the run, and the word the original and the counterfactual have
        next at their own reading positions.
    keep : np.ndarray
        ``[pair]``: the kept pairs.

    Returns
    -------
    Check
        ``value`` (``{"mean", "std"}``, population standard deviation) and ``rates`` (role of ``config.ROLES`` ->
        share of the kept pairs); every number ``None`` when no pair is kept.

    Examples
    --------
    >>> ld, keep = np.array([0.0, 5.0, 9.0]), np.array([True, True, False])
    >>> cell(ld, np.zeros(3), np.full(3, 10.0), np.array([7, 8, 9]), np.array([7, 7, 7]), np.array([8, 8, 8]), keep)
    {'value': {'mean': 0.25, 'std': 0.25}, 'rates': {'original': 0.5, 'counterfactual': 0.5, 'other': 0.0}}
    >>> cell(ld, np.zeros(3), np.full(3, 10.0), np.array([7, 8, 9]), np.array([7, 7, 7]), np.array([8, 8, 8]), ~keep.astype(bool) & False)["value"]
    {'mean': None, 'std': None}
    """
    if not keep.any():
        return {"value": {"mean": None, "std": None}, "rates": dict.fromkeys(ROLES)}
    value = ((ld - ld_original) / (ld_counterfactual - ld_original))[keep]
    rates = [float((top == gold_original)[keep].mean()), float((top == gold_counterfactual)[keep].mean())]
    return {"value": {"mean": finite(value.mean()), "std": finite(value.std())}, "rates": dict(zip(ROLES, [*rates, 1.0 - sum(rates)]))}


@torch.no_grad()
def check(bridge, contrast_name: str, variant: str, direction: str, n_pairs: int = 64) -> Check:
    """The numbers of one contrast, variant and direction at offset 0.

    Returns
    -------
    Check
        - ``contrast``, ``variant``, ``direction``, ``n_pairs``, ``n_kept`` (the grid's kept pairs), ``j``, ``swap``,
          ``verb``.
        - ``m2`` and ``mrel`` (:data:`MEASUREMENTS`), each with ``read_original`` and ``read_counterfactual`` (the
          reading position of the measurement in each sentence) and
          - ``source_swapped`` and ``words_swapped``, the two hybrid inputs, each with ``value`` and ``rates``
            (:func:`cell`, read at the last position), ``tokens`` (pair 0's input as words, with ``<bos>`` and
            ``<sep>``) and ``n_first`` (how many of the leading tokens are the first sentence's: ``<bos>``, its
            head-initial words and ``<sep>``; the rest are the other sentence's head-final words up to its reading
            position);
          - ``joint``: patch (:data:`JOINT_PATCHES`) -> ``positions`` (the positions patched together) and, per site
            of :data:`JOINT_SITES`, ``value`` and ``rates``, read at ``read_original`` of the patched original.
    """
    pairs = sample_pairs(contrast_name, variant, n_pairs)
    at, forward = pairs[0].layout, direction == VERB_INTO_ADJ
    first, second = ("adjective", "verb") if forward else ("verb", "adjective")  # the original and the counterfactual
    ids_original, ids_counterfactual = encode([pair.original(direction) for pair in pairs]), encode([pair.counterfactual(direction) for pair in pairs])
    n_original, n_counterfactual = (at.n_adjective, at.n_verb) if forward else (at.n_verb, at.n_adjective)
    words, sites = token_ids(pairs), residual_sites(bridge.cfg.n_layers)
    tokens = {"m2": (words.swapped, words.shared), "mrel": (words.relativizer, words.shared)}  # LD = logit(first) - logit(second)
    reads = {"m2": (at.m2(first), at.m2(second)), "mrel": (at.rel(first), at.rel(second))}

    def run(ids: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(ids)
        return bridge(tensor, **position_ids(tensor, 0)).float().numpy()

    logits_original = run(ids_original)
    tensor_original, tensor_counterfactual = torch.as_tensor(ids_original), torch.as_tensor(ids_counterfactual)
    logits_counterfactual, cache = bridge.run_with_cache(tensor_counterfactual, names_filter=lambda name: name in sites,
                                                         **position_ids(tensor_counterfactual, 0))
    logits_counterfactual = logits_counterfactual.float().numpy()
    keep = translated(logits_original, ids_original, n_original) & translated(logits_counterfactual, ids_counterfactual, n_counterfactual)

    joint_logits: dict[str, dict[str, np.ndarray]] = {}
    joint_positions = dict(zip(JOINT_PATCHES, ([at.swap, at.verb], list(range(1, at.verb + 1)))))
    for patch, positions in joint_positions.items():
        joint_logits[patch] = {}
        for label, site in zip(JOINT_SITES, sites[1:3]):  # after layer 0, after layer 1
            def overwrite(stream: torch.Tensor, hook=None, site: str = site, positions: list[int] = positions) -> torch.Tensor:
                stream[:, positions] = cache[site][:, positions]
                return stream

            patched = bridge.run_with_hooks(tensor_original, fwd_hooks=[(site, overwrite)], **position_ids(tensor_original, 0))
            joint_logits[patch][label] = patched.float().numpy()

    out: Check = {"contrast": contrast_name, "variant": variant, "direction": direction, "n_pairs": len(pairs), "n_kept": int(keep.sum()),
                  "j": at.j, "swap": at.swap, "verb": at.verb}
    for name in MEASUREMENTS:
        (plus, minus), (read_original, read_counterfactual) = tokens[name], reads[name]
        ld_original = logit_difference(logits_original[:, read_original], plus, minus)
        ld_counterfactual = logit_difference(logits_counterfactual[:, read_counterfactual], plus, minus)
        gold_original, gold_counterfactual = ids_original[:, read_original + 1], ids_counterfactual[:, read_counterfactual + 1]

        def at_position(logits: np.ndarray, position: int) -> Check:
            return cell(logit_difference(logits[:, position], plus, minus), ld_original, ld_counterfactual, logits[:, position].argmax(-1),
                        gold_original, gold_counterfactual, keep)

        def hybrid(source: np.ndarray, n_source: int, target: np.ndarray, n_target: int, read_target: int) -> Check:
            # the head-initial side of one sentence, then the head-final words the other sentence's reading position has in its input
            ids = np.concatenate([source[:, :n_source + 2], target[:, n_target + 2:read_target + 1]], 1)
            return {**at_position(run(ids), ids.shape[1] - 1), "tokens": list(VOCAB.decode(ids[0].tolist())), "n_first": n_source + 2}

        out[name] = {"read_original": read_original, "read_counterfactual": read_counterfactual,
                     "source_swapped": hybrid(ids_counterfactual, n_counterfactual, ids_original, n_original, read_original),
                     "words_swapped": hybrid(ids_original, n_original, ids_counterfactual, n_counterfactual, read_counterfactual),
                     "joint": {patch: {"positions": joint_positions[patch],
                                       **{label: at_position(joint_logits[patch][label], read_original) for label in JOINT_SITES}}
                               for patch in JOINT_PATCHES}}
    return out


def row_cells(numbers: Check) -> list[str]:
    """The cells of a row of the page for one measurement of a check (``check[name]``), after the kept count.

    Returns
    -------
    list[str]
        ``mean ± std`` of the normalized measurement and the rates ``top = original's gold word / counterfactual's
        gold word`` for each hybrid input, then ``mean ± std`` for the four joint patches.

    Examples
    --------
    >>> one = {"value": {"mean": 0.3741, "std": 0.0612}, "rates": {"original": 0.0, "counterfactual": 1.0, "other": 0.0}}
    >>> joint = {patch: {"positions": [3, 5], "Layer 0": one, "Layer 1": one} for patch in JOINT_PATCHES}
    >>> row_cells({"source_swapped": one, "words_swapped": one, "joint": joint})
    ['0.37 ± 0.06', '0.00 / 1.00', '0.37 ± 0.06', '0.00 / 1.00', '0.37 ± 0.06', '0.37 ± 0.06', '0.37 ± 0.06', '0.37 ± 0.06']
    >>> none = {"value": {"mean": None, "std": None}, "rates": dict.fromkeys(ROLES)}  # a grid with no kept pair
    >>> row_cells({"source_swapped": none, "words_swapped": one, "joint": joint})[:2]
    ['nan ± nan', 'nan / nan']
    """
    def two(value: float | None) -> str:
        return "nan" if value is None else f"{value:.2f}"

    def value(one: Check) -> str:
        return f"{two(one['value']['mean'])} ± {two(one['value']['std'])}"

    row = []
    for name in ("source_swapped", "words_swapped"):
        row += [value(numbers[name]), f"{two(numbers[name]['rates']['original'])} / {two(numbers[name]['rates']['counterfactual'])}"]
    return row + [value(numbers["joint"][patch][site]) for patch in JOINT_PATCHES for site in JOINT_SITES]


def checks(seed: int) -> list[Check]:
    """Every check of one seed, in the order of the page's rows. Loads the model."""
    bridge = load_seed(seed)
    return [check(bridge, contrast_name, variant, direction) for contrast_name in CONTRAST_NAMES for variant in VARIANTS for direction in DIRECTIONS]


def page_text(seed: int, numbers: list[Check]) -> str:
    """The page of one seed: per measurement a table with one row per contrast, variant and direction.

    Examples
    --------
    >>> [line for line in page_text(42, []).splitlines() if line.startswith("#")]  # doctest: +NORMALIZE_WHITESPACE
    ['# Experiment 5, seed 42: how much of a head-final measurement each side of the input decides', '## M2',
     "## The relativizer measurement (the first design's M2, for the record)"]
    """
    lines = [f"# Experiment 5, seed {seed}: how much of a head-final measurement each side of the input decides", "",
             "Written by `run_prefix_check.py`; offset 0; an extra check, not part of the confirmed design. "
             "A value is the grid's normalized measurement (0 = the original's value, 1 = the counterfactual's), mean ± population "
             "standard deviation over the kept pairs. `top` is the share of kept pairs whose top prediction is the "
             "original's gold word / the counterfactual's gold word at the reading position of the measurement.", "",
             "- **Source swapped:** the counterfactual's head-initial words and `<sep>`, then the original's head-final words up to "
             "the reading position. This is the measurement when the whole head-initial side is the counterfactual's; a patch of one "
             "cell leaves the run in a mixed state and can overshoot it.",
             "- **Head-final words swapped:** the original's head-initial words and `<sep>`, then the counterfactual's "
             "head-final words up to its own reading position.",
             "- **Joint patches:** the counterfactual's residual stream written into the original at several positions "
             "at once, after layer 0 or after layer 1.",
             "- **M2** is `LD = logit(swapped verb) - logit(shared verb)` where the relative clause's noun has just been written. The "
             "head-final words up to that position end with the noun in both sentences; the adjective sentence has the adjective before it.",
             "- **The relativizer measurement** is `LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted. "
             "The `j` head-final words before it differ between the two sentences."]
    for name in MEASUREMENTS:
        lines += ["", f"## {MEASUREMENT_TITLES[name]}", "", HEADER, "|" + "---|" * (HEADER.count("|") - 1)]
        for one in numbers:
            lines.append(f"| {one['contrast']} | {one['variant']} | {one['direction']} | {one['n_kept']} | " + " | ".join(row_cells(one[name])) + " |")
    return "\n".join(lines) + "\n"


def json_text(seed: int, numbers: list[Check]) -> str:
    """``prefix_check.json`` of one seed: ``{"experiment", "check", "seed", "offset", "roles", "measurements",
    "joint_sites", "joint_patches", "checks": {name: check}}`` with one line per check, strict JSON.

    Examples
    --------
    >>> stored = json.loads(json_text(42, []))
    >>> stored["checks"], stored["joint_sites"], stored["measurements"], stored["roles"]
    ({}, ['Layer 0', 'Layer 1'], ['m2', 'mrel'], ['original', 'counterfactual', 'other'])
    """
    head = {"experiment": "exp5", "check": "prefix", "seed": seed, "offset": 0, "roles": list(ROLES), "measurements": list(MEASUREMENTS),
            "joint_sites": list(JOINT_SITES), "joint_patches": list(JOINT_PATCHES)}
    lines = [f"{json.dumps(check_name(one['contrast'], one['variant'], one['direction']))}: {json.dumps(one, allow_nan=False)}" for one in numbers]
    return json.dumps(head, allow_nan=False)[:-1] + ', "checks": {\n' + ",\n".join(lines) + "\n}}\n"


def main(argv: list[str] | None = None) -> None:
    """Run the check of one seed and write the page and, beside it, the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="default: results/seed<seed>/prefix_check.md; the JSON file goes beside it")
    args = parser.parse_args(argv)
    out = args.out or HERE / "results" / f"seed{args.seed}" / "prefix_check.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    numbers = checks(args.seed)
    out.write_text(page_text(args.seed, numbers))
    (out.parent / JSON_FILE).write_text(json_text(args.seed, numbers))
    print(out)
    print(out.parent / JSON_FILE)


if __name__ == "__main__":
    main()
