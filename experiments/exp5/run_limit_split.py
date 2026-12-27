"""Extra check on the known limit of M2 in ``verb_into_adj``; not part of the confirmed design and not in the paper.

M2 is ``LD = logit(swapped verb) - logit(shared verb)``, normalized. In ``verb_into_adj`` the original is the adjective
sentence, which does not contain the swapped verb, and with the patch at the shared verb the mean of M2 stays near 0.5
in every grid (README, section "Measurements", known limit). This script asks which of the two logits moves. For every
seed, contrast and variant at offset 0, with the counterfactual's residual stream written into the original at the
shared verb's position after layer 0, after layer 1 and after layer 2, it reads the two logits at the original's M2
position before and after the patch and splits M2 into two parts that add up to it, per pair::

    M2 = [change of logit(swapped verb)] / (LD_counterfactual - LD_original)      the swapped verb's part
       + [-change of logit(shared verb)] / (LD_counterfactual - LD_original)      the shared verb's part

The denominator is positive in ``verb_into_adj``, so the swapped verb's part is positive when its logit rises and the
shared verb's part is positive when its logit falls. Means are over the kept pairs of the grid (both sentences
translated); a contrast and variant with fewer than ``config.MIN_KEPT`` kept pairs has no row, as in the grids.

Run from the repository root (CPU, under a minute for the five seeds; one model is in memory at a time)::

    uv run python experiments/exp5/run_limit_split.py

It writes ``results/limit_split.json`` (one row per seed, contrast, variant and site, unrounded) and
``results/limit_split.md`` (the ranges per site and per seed). Where a seed's ``grids.json`` is on disk, the page also
states how far the mean of M2 computed here is from the saved mean of the same cell; the two are separate runs of the
model through the same patching code (``closuregrid.patch_runs``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "src")]

from experiments.exp5.closuregrid import PatchedRuns, encode, load_seed, patch_runs, token_ids, unpatched_values  # noqa: E402
from experiments.exp5.config import CONTRAST_NAMES, MAIN_OFFSET, MIN_KEPT, N_PAIRS, RESULTS, SEEDS, SITE_LABELS, VARIANTS, VERB_INTO_ADJ  # noqa: E402
from experiments.exp5.gridreport import GRIDS_FILE, grid_name, read_grids  # noqa: E402
from experiments.exp5.pairs import Pair, sample_pairs  # noqa: E402

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

JSON_FILE: str = "limit_split.json"
"""Name of the file of the unrounded rows, in ``results/``."""

PAGE_FILE: str = "limit_split.md"
"""Name of the page, beside the JSON file."""

DIRECTION: str = VERB_INTO_ADJ
"""The direction of the check: the one whose original does not contain the swapped verb."""

SPLIT_SITES: tuple[str, ...] = SITE_LABELS[1:4]
"""The sites of the check: after layer 0, after layer 1 and after layer 2. At the embedding the shared verb is the same
word in both runs, and after layer 3 a head-initial position reaches only its own logits, so both give 0."""

Row = dict[str, Any]
"""The numbers of one seed, contrast, variant and site as JSON types; :func:`split` and :func:`grid_rows` list the keys."""


def split(before: np.ndarray, after: np.ndarray, swapped: np.ndarray, shared: np.ndarray, ld_original: np.ndarray,
          ld_counterfactual: np.ndarray, keep: np.ndarray) -> Row:
    """M2 of one cell split into the part of each of its two logits, over the kept pairs.

    Parameters
    ----------
    before, after : np.ndarray
        ``[pair, vocab]``: the logits at the original's M2 position without the patch and with it.
    swapped, shared : np.ndarray
        ``[pair]`` token ids: each pair's swapped verb and shared verb.
    ld_original, ld_counterfactual : np.ndarray
        ``[pair]``: the unpatched ``LD = logit(swapped verb) - logit(shared verb)`` of the original at its M2 position
        and of the counterfactual at its own.
    keep : np.ndarray
        ``[pair]``: the kept pairs; at least one.

    Returns
    -------
    Row
        - ``n_kept``.
        - ``m2_mean``: the mean of M2, ``(LD patched - LD original) / (LD counterfactual - LD original)``;
          ``m2_max_pair``, its largest value in a kept pair; ``pairs_above_half``, how many kept pairs are above 0.5.
        - ``d_swapped_mean``, ``d_swapped_min``, ``d_swapped_max``: the change of ``logit(swapped verb)``, patched
          minus unpatched; ``d_shared_mean``: the mean change of ``logit(shared verb)``.
        - ``part_swapped`` and ``part_shared``: the means of the two parts of M2 (module docstring). They add up to
          ``m2_mean``.

    Examples
    --------
    Two kept pairs with ``LD`` from -8 to +8. In the first the patch lowers the shared verb's logit by 8; in the second
    it raises the swapped verb's logit by 4. The third pair is not kept.

    >>> before = np.array([[0.0, 8.0, 0.0], [0.0, 8.0, 0.0], [0.0, 8.0, 0.0]])  # token 0 the swapped verb, token 1 the shared verb
    >>> after = np.array([[0.0, 0.0, 0.0], [4.0, 8.0, 0.0], [90.0, 8.0, 0.0]])
    >>> row = split(before, after, np.zeros(3, int), np.ones(3, int), np.full(3, -8.0), np.full(3, 8.0), np.array([True, True, False]))
    >>> row["n_kept"], row["m2_mean"], row["part_swapped"], row["part_shared"], row["d_swapped_mean"], row["d_shared_mean"]
    (2, 0.375, 0.125, 0.25, 2.0, -4.0)
    >>> row["m2_max_pair"], row["pairs_above_half"], row["d_swapped_min"], row["d_swapped_max"]
    (0.5, 0, 0.0, 4.0)
    """
    assert keep.any(), "no kept pair"
    rows = np.arange(len(before))
    before, after = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    d_swapped = (after[rows, swapped] - before[rows, swapped])[keep]
    d_shared = (after[rows, shared] - before[rows, shared])[keep]
    denominator = (np.asarray(ld_counterfactual, dtype=np.float64) - np.asarray(ld_original, dtype=np.float64))[keep]
    m2 = (d_swapped - d_shared) / denominator
    return {"n_kept": int(keep.sum()), "m2_mean": float(m2.mean()), "m2_max_pair": float(m2.max()), "pairs_above_half": int((m2 > 0.5).sum()),
            "d_swapped_mean": float(d_swapped.mean()), "d_swapped_min": float(d_swapped.min()), "d_swapped_max": float(d_swapped.max()),
            "d_shared_mean": float(d_shared.mean()),
            "part_swapped": float((d_swapped / denominator).mean()), "part_shared": float((-d_shared / denominator).mean())}


def grid_rows(pairs: Sequence[Pair], runs: PatchedRuns, min_kept: int = MIN_KEPT) -> list[Row]:
    """The rows of one contrast and variant from the logits of its runs: one per site of :data:`SPLIT_SITES`. No model is run.

    Parameters
    ----------
    pairs : Sequence[Pair]
        Of one contrast and variant.
    runs : PatchedRuns
        From :func:`patch_at_verb`: the adjective sentences as originals, the verb sentences as counterfactuals,
        patched at the shared verb alone and read at the adjective sentence's M2 position alone.
    min_kept : int

    Returns
    -------
    list[Row]
        Per site ``contrast``, ``variant``, ``site`` and the keys of :func:`split`; empty when fewer than ``min_kept``
        pairs are kept.
    """
    at, ids = pairs[0].layout, token_ids(pairs)
    assert runs.positions == (at.verb,) and runs.read_positions == (at.m2_adjective,), (runs.positions, runs.read_positions)
    assert len(runs.sites) == len(SITE_LABELS), runs.sites
    unpatched = unpatched_values(pairs, runs.original_logits, runs.counterfactual_logits)  # the original is the adjective sentence
    if unpatched.keep.sum() < min_kept:
        return []
    before = runs.original_logits[:, at.m2_adjective]
    return [{"contrast": pairs[0].contrast, "variant": pairs[0].variant, "site": label,
             **split(before, runs.logits[:, SITE_LABELS.index(label), 0, 0], ids.swapped, ids.shared, unpatched.ld_adjective,
                     unpatched.ld_verb, unpatched.keep)}
            for label in SPLIT_SITES]


def patch_at_verb(bridge: TransformerBridge, pairs: Sequence[Pair], offset: int = MAIN_OFFSET) -> PatchedRuns:
    """The runs of the check: the verb sentence's residual stream written into the adjective sentence at the shared
    verb, at every site, read at the adjective sentence's M2 position.

    Examples
    --------
    >>> patch_at_verb(load_seed(42), sample_pairs("C4", n_pairs=2)).logits.shape  # doctest: +SKIP
    (2, 5, 1, 1, 271)
    """
    at = pairs[0].layout
    return patch_runs(bridge, encode([pair.original(DIRECTION) for pair in pairs]), encode([pair.counterfactual(DIRECTION) for pair in pairs]),
                      (at.verb,), (at.m2_adjective,), offset)


def seed_rows(seed: int, n_pairs: int = N_PAIRS) -> list[Row]:
    """Every row of one seed, in the order of the contrasts, variants and sites. Loads the model."""
    bridge = load_seed(seed)
    rows: list[Row] = []
    for contrast_name in CONTRAST_NAMES:
        for variant in VARIANTS:
            pairs = sample_pairs(contrast_name, variant, n_pairs)
            rows += [{"seed": seed, **row} for row in grid_rows(pairs, patch_at_verb(bridge, pairs))]
    return rows


def saved_differences(rows: Sequence[Row], results: Path = RESULTS) -> tuple[int, float | None]:
    """How far the means of M2 of the rows are from the saved means of the same cells.

    Parameters
    ----------
    rows : Sequence[Row]
    results : Path
        The folder with one ``seed<seed>/grids.json`` per seed.

    Returns
    -------
    tuple[int, float | None]
        How many rows have their cell in a reported grid of a ``grids.json`` on disk, and the largest absolute difference
        of the two means over those rows (``None`` when there is none).

    Examples
    --------
    >>> saved_differences([{"seed": 42, "contrast": "C1", "variant": "bare", "site": "Layer 0", "m2_mean": 0.4}], Path("no/such/folder"))
    (0, None)
    """
    records = {seed: read_grids(results / f"seed{seed}" / GRIDS_FILE, seed) for seed in sorted({row["seed"] for row in rows})}
    differences = []
    for row in rows:
        rec = records[row["seed"]].get(grid_name(row["contrast"], row["variant"], DIRECTION, MAIN_OFFSET))
        if rec is not None and rec["reported"]:
            saved = rec["m2"]["mean"][rec["site_labels"].index(row["site"])][rec["positions"].index(rec["layout"]["verb"])]
            differences.append(abs(row["m2_mean"] - saved))
    return len(differences), max(differences, default=None)


def ranges(rows: Sequence[Row]) -> Row:
    """What the page says about a group of rows (one site, or one site of one seed).

    Returns
    -------
    Row
        ``n_grids``; the smallest and the largest value over the rows (``[low, high]``) of ``d_shared_mean``,
        ``part_shared``, ``d_swapped_mean``, ``part_swapped`` and ``m2_mean``; ``n_swapped_rises``, the rows whose mean
        change of the swapped verb's logit is positive; ``n_shared_larger``, the rows where the shared verb's part is
        larger in absolute value than the swapped verb's.

    Examples
    --------
    >>> rows = [{"d_shared_mean": -9.0, "part_shared": 0.3, "d_swapped_mean": 2.0, "part_swapped": 0.1, "m2_mean": 0.4},
    ...         {"d_shared_mean": -1.0, "part_shared": 0.0, "d_swapped_mean": -3.0, "part_swapped": -0.1, "m2_mean": -0.1}]
    >>> found = ranges(rows)
    >>> found["n_grids"], found["d_shared_mean"], found["part_swapped"], found["n_swapped_rises"], found["n_shared_larger"]
    (2, [-9.0, -1.0], [-0.1, 0.1], 1, 1)
    """
    out: Row = {"n_grids": len(rows)}
    for key in ("d_shared_mean", "part_shared", "d_swapped_mean", "part_swapped", "m2_mean"):
        out[key] = [min(row[key] for row in rows), max(row[key] for row in rows)]
    out["n_swapped_rises"] = sum(row["d_swapped_mean"] > 0 for row in rows)
    out["n_shared_larger"] = sum(abs(row["part_shared"]) > abs(row["part_swapped"]) for row in rows)
    return out


def range_cells(found: Row) -> list[str]:
    """The cells of a row of the page after its label, from :func:`ranges`.

    Examples
    --------
    >>> range_cells({"n_grids": 2, "d_shared_mean": [-9.0, -1.0], "part_shared": [0.0, 0.3], "d_swapped_mean": [-3.0, 2.0],
    ...              "part_swapped": [-0.1, 0.1], "m2_mean": [-0.1, 0.4], "n_swapped_rises": 1, "n_shared_larger": 1})
    ['2', '-9.0 to -1.0', '+0.00 to +0.30', '-3.0 to +2.0', '-0.10 to +0.10', '1 of 2', '1 of 2', '-0.10 to 0.40']
    """
    def span(key: str, form: str) -> str:
        low, high = found[key]
        return f"{low:{form}} to {high:{form}}"

    n = found["n_grids"]
    return [str(n), span("d_shared_mean", "+.1f"), span("part_shared", "+.2f"), span("d_swapped_mean", "+.1f"), span("part_swapped", "+.2f"),
            f"{found['n_swapped_rises']} of {n}", f"{found['n_shared_larger']} of {n}", span("m2_mean", ".2f")]


COLUMNS: tuple[str, ...] = (
    "Grids", "Change of logit(shared verb), mean per grid", "The shared verb's part of M2", "Change of logit(swapped verb), mean per grid",
    "The swapped verb's part of M2", "Grids where the swapped verb's logit rises", "Grids where the shared verb's part is the larger one",
    "M2, mean per grid")
"""The columns of the page's tables after the label, in the order of :func:`range_cells`."""


def page_text(rows: Sequence[Row], results: Path = RESULTS) -> str:
    """The page: the ranges over the grids per site, and per seed after layer 0.

    Examples
    --------
    >>> [line for line in page_text([]).splitlines() if line.startswith("#")]
    ['# Experiment 5: M2 at the shared verb in `verb_into_adj`, split into its two logits']
    """
    lines = ["# Experiment 5: M2 at the shared verb in `verb_into_adj`, split into its two logits", "",
             "Written by `run_limit_split.py`; offset 0; an extra check, not part of the confirmed design. The counterfactual's (the verb "
             "sentence's) residual stream is written into the original (the adjective sentence) at the shared verb's position and one "
             "site, and `logit(swapped verb)` and `logit(shared verb)` are read at the original's M2 position before and after. "
             "M2 is the sum of two parts: the change of the swapped verb's logit, and minus the change of the shared verb's logit, each "
             "divided by `LD_counterfactual - LD_original`. A grid is one seed, contrast and variant with at least "
             f"{MIN_KEPT} kept pairs; its numbers are means over its kept pairs, and a range is over the grids. "
             f"The rows, unrounded, are in `{JSON_FILE}`.", ""]
    n_saved, difference = saved_differences(rows, results)
    if n_saved:
        lines += [f"The mean of M2 computed here differs from the saved mean of the same cell (`seed<seed>/grids.json`) by at most "
                  f"{difference:.1e}, over {n_saved} of the {len(rows)} rows.", ""]

    def table(label: str, groups: Sequence[tuple[str, Sequence[Row]]]) -> list[str]:
        header = [label, *COLUMNS]
        return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                *("| " + " | ".join([name, *range_cells(ranges(group))]) + " |" for name, group in groups if group), ""]

    lines += table("Site", [(site, [row for row in rows if row["site"] == site]) for site in SPLIT_SITES])
    first = SPLIT_SITES[0]
    lines += [f"Per seed, after {first.lower()}:", ""]
    lines += table("Seed", [(str(seed), [row for row in rows if row["site"] == first and row["seed"] == seed])
                            for seed in sorted({row["seed"] for row in rows})])
    return "\n".join(lines).rstrip("\n") + "\n"


def json_text(rows: Sequence[Row]) -> str:
    """``limit_split.json``: ``{"experiment", "check", "direction", "offset", "sites", "seeds", "summary": {site:
    ranges}, "rows": [row]}`` with one line per row, strict JSON.

    Examples
    --------
    >>> stored = json.loads(json_text([]))
    >>> stored["check"], stored["direction"], stored["offset"], stored["sites"], stored["rows"], stored["summary"]
    ('limit_split', 'verb_into_adj', 0, ['Layer 0', 'Layer 1', 'Layer 2'], [], {})
    """
    by_site = {site: [row for row in rows if row["site"] == site] for site in SPLIT_SITES}
    head = {"experiment": "exp5", "check": "limit_split", "direction": DIRECTION, "offset": MAIN_OFFSET, "sites": list(SPLIT_SITES),
            "seeds": sorted({row["seed"] for row in rows}), "summary": {site: ranges(group) for site, group in by_site.items() if group}}
    lines = [json.dumps(row, allow_nan=False) for row in rows]
    return json.dumps(head, allow_nan=False)[:-1] + ', "rows": [\n' + ",\n".join(lines) + "\n]}\n"


def main(argv: list[str] | None = None) -> None:
    """Run the check on the seeds, one model at a time, and write the page and the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--out", type=Path, default=None, help=f"default: results/{PAGE_FILE}; the JSON file goes beside it")
    args = parser.parse_args(argv)
    out = args.out or RESULTS / PAGE_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    for seed in args.seeds:
        rows += seed_rows(seed)  # the model of the seed is freed when seed_rows returns
        print(f"seed {seed}: {sum(row['seed'] == seed for row in rows)} rows", flush=True)
    out.write_text(page_text(rows))
    (out.parent / JSON_FILE).write_text(json_text(rows))
    print(out)
    print(out.parent / JSON_FILE)


if __name__ == "__main__":
    main()
