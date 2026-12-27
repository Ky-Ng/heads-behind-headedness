"""Residual-stream grids of Experiment 5 on one seed: every contrast, variant, direction and offset. CPU, a few minutes.

    uv run python experiments/exp5/run_closure_grids.py --seed 42
    uv run python experiments/exp5/run_closure_grids.py --seed 43 --contrasts C1 C1-trained --variants bare --offsets 0

loads the checkpoint of the seed once and writes, under ``results/seed<seed>/``,

    <contrast>_<variant>_<direction>_offset<o>.png   the heat map of a grid: M2, M1 where reported, the control M0 (smaller)
    <contrast>_<variant>_<direction>_offset<o>.npz   its per-pair arrays (every pair, with the mask of the kept pairs)
    grids.json                                       the record of every grid of the seed: all a figure or a page shows
    summary.md                                       offset 0 grid by grid, the other offsets against offset 0, the checks

M2 is ``logit(swapped verb) - logit(shared verb)`` where the relative clause's noun has just been written (redefined on
2026-12-22; ``closuregrid`` and the README's section "Measurements"). The first design's M2 is in the records and the
arrays as the relativizer measurement (``mrel``), without verdicts.

The default is all 96 grids: 8 contrasts x 2 variants x 2 directions x 3 offsets, 64 pairs each. A grid with fewer than
16 kept pairs is not an error: its heat map is blank and states the kept count, and its statistics are ``null``.

``grids.json`` and ``summary.md`` are written again after every grid, so a run that stops part-way (an error, Ctrl-C)
leaves the records and the summary of every grid it finished.

``--out DIR`` writes into another folder (the files go into ``DIR`` itself). When ``DIR`` already holds a ``grids.json``
of the same seed, the grids of this run replace those of the same name in it and the others stay, so a part of the
grids can be run again; ``summary.md`` always covers every grid of ``grids.json``. Seed 42 is read from
``residualpatching.model.checkpoint_dir``, the other seeds from the Hub cache (``closuregrid.load_seed``).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.exp5.closuregrid import closure_grid, load_seed
from experiments.exp5.config import CONTRAST_NAMES, DIRECTIONS, N_PAIRS, OFFSETS, RESULTS, SEEDS, VARIANTS
from experiments.exp5.gridreport import GRIDS_FILE, SUMMARY_FILE, Record, draw, read_grids, record, save_arrays, summary, write_grids

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


def seed_folder(seed: int) -> Path:
    """Where the grids of a seed are written by default.

    Examples
    --------
    >>> seed_folder(43).relative_to(RESULTS).as_posix()
    'seed43'
    """
    return RESULTS / f"seed{seed}"


def write_records(out: Path, seed: int, records: Mapping[str, Record]) -> None:
    """Write ``grids.json`` and ``summary.md`` of a seed's folder from its records.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_records(Path(tmp), 42, {})
    ...     print(sorted(path.name for path in Path(tmp).iterdir()), read_grids(Path(tmp) / GRIDS_FILE, 42))
    ['grids.json', 'summary.md'] {}
    """
    write_grids(out / GRIDS_FILE, seed, records.values())
    (out / SUMMARY_FILE).write_text(summary(records.values(), seed))


def run(bridge: TransformerBridge, seed: int, out: Path, contrasts: Sequence[str] = CONTRAST_NAMES, variants: Sequence[str] = VARIANTS,
        directions: Sequence[str] = DIRECTIONS, offsets: Sequence[int] = OFFSETS, n_pairs: int = N_PAIRS, verbose: bool = True) -> dict[str, Record]:
    """Run the requested grids on a loaded model and write every output of the seed.

    After each grid its heat map and arrays are written, and then ``grids.json`` and ``summary.md`` again
    (:func:`write_records`), so the folder is consistent whenever the run stops.

    Parameters
    ----------
    bridge : TransformerBridge
        The model of ``seed`` (``closuregrid.load_seed``).
    seed : int
        Recorded in the outputs.
    out : Path
        Folder of the outputs; created when missing.
    contrasts, variants, directions : Sequence[str]
    offsets : Sequence[int]
    n_pairs : int
    verbose : bool
        Print one line per grid.

    Returns
    -------
    dict[str, Record]
        Name -> record of every grid now in ``out / "grids.json"``: those of this run and those the file held before.

    Raises
    ------
    ValueError
        When ``out`` holds the ``grids.json`` of another seed.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:  # doctest: +SKIP
    ...     records = run(load_seed(42), 42, Path(tmp), ["C1"], ["bare"], ["verb_into_adj"], [0], verbose=False)
    ...     print(sorted(path.name for path in Path(tmp).iterdir()), records["C1_bare_verb_into_adj_offset0"]["kept_text"])
    ['C1_bare_verb_into_adj_offset0.npz', 'C1_bare_verb_into_adj_offset0.png', 'grids.json', 'summary.md'] 64 of 64 pairs translated
    """
    records = read_grids(out / GRIDS_FILE, seed)
    wanted = [(name, variant, direction, offset) for name in contrasts for variant in variants for direction in directions for offset in offsets]
    for done, (name, variant, direction, offset) in enumerate(wanted, start=1):
        start = time.perf_counter()
        grid = closure_grid(bridge, name, variant, direction, offset, n_pairs)
        patched = time.perf_counter()
        rec = record(grid, seed)
        save_arrays(grid, out / rec["arrays"])
        draw(rec, out / rec["figure"])
        records[rec["name"]] = rec
        write_records(out, seed, records)
        if verbose:
            print(f"[{done}/{len(wanted)}] {rec['name']}: {rec['kept_text']}{'' if rec['reported'] else ' (not reported)'}; "
                  f"grid {patched - start:.1f} s, files {time.perf_counter() - patched:.1f} s", flush=True)
    if not wanted:
        write_records(out, seed, records)
    return read_grids(out / GRIDS_FILE, seed)


def main(argv: Sequence[str] | None = None) -> None:
    """Load the checkpoint of a seed, run the grids and write the figures, the records, the arrays and the summary.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main(["--seed", "42", "--contrasts", "C1", "--variants", "bare", "--offsets", "0"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS, help="training seed of the checkpoint")
    parser.add_argument("--contrasts", nargs="+", default=list(CONTRAST_NAMES), choices=CONTRAST_NAMES, metavar="CONTRAST",
                        help="default: " + " ".join(CONTRAST_NAMES))
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--directions", nargs="+", default=list(DIRECTIONS), choices=DIRECTIONS)
    parser.add_argument("--offsets", type=int, nargs="+", default=list(OFFSETS), help="position offsets (default 0 50 99)")
    parser.add_argument("--pairs", type=int, default=N_PAIRS, help=f"pairs per grid (default {N_PAIRS})")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR", help="folder of the outputs (default results/seed<seed>)")
    args = parser.parse_args(argv)
    import torch

    torch.set_num_threads(2)
    out = args.out if args.out is not None else seed_folder(args.seed)
    start = time.perf_counter()
    bridge = load_seed(args.seed)
    print(f"seed {args.seed} loaded in {time.perf_counter() - start:.1f} s", flush=True)
    records = run(bridge, args.seed, out, args.contrasts, args.variants, args.directions, args.offsets, args.pairs)
    print(f"{len(records)} grids in {out / GRIDS_FILE}; {time.perf_counter() - start:.0f} s in all")
    print(out / SUMMARY_FILE)


if __name__ == "__main__":
    main()
