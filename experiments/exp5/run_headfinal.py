"""The head-final residual patch of Experiment 5 on one seed: every contrast, variant, direction and offset. CPU; in the
smoke run on seed 42 a grid took 0.5 to 1.3 s to run and 0.2 to 0.6 s to write with its figure (2 threads).

    uv run python experiments/exp5/run_headfinal.py --seed 42
    uv run python experiments/exp5/run_headfinal.py --seed 43 --contrasts C1 C3 --variants bare --offsets 0

loads the checkpoint of the seed once and writes, under ``results/seed<seed>/``,

    headfinal_<contrast>_<variant>_<direction>_offset<o>.png   the heat map of a grid: M2 by site and patched position
    headfinal_<contrast>_<variant>_<direction>_offset<o>.npz   its per-pair arrays (every pair, with the mask of the kept pairs)
    headfinal.json                                             the record of every grid of the seed, numbers unrounded
    headfinal.md                                               offset 0 grid by grid, then the checks of every grid

The residual grids (``run_closure_grids.py``) patch head-initial positions only. This patch writes the counterfactual's
residual stream into the original at one position from ``<sep>`` on (``<sep>``, the head-final words before the first
one on which the two translations differ, and the M2 reading position itself, each from the counterfactual's aligned
position) and one of the five sites, and reads M2 at the M2 reading position. ``headfinal`` has the definitions.

The pairs and the kept-pair rule are the residual grids'. A grid with fewer than 16 kept pairs is not an error: its
heat map is grey and states the kept count, and its record has no numbers.

``headfinal.json`` and ``headfinal.md`` are written again after every grid. ``--out DIR`` writes into another folder;
when it already holds a ``headfinal.json`` of the same seed, the grids of this run replace those of the same name and
the others stay.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.exp5.headfinal import PAGE_FILE, RECORDS_FILE, draw, head_final_grid, page, record, save_arrays, write_records
from experiments.exp5.closuregrid import load_seed
from experiments.exp5.config import CONTRAST_NAMES, DIRECTIONS, N_PAIRS, OFFSETS, SEEDS, VARIANTS
from experiments.exp5.gridreport import Record, read_grids
from experiments.exp5.run_closure_grids import seed_folder

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


def write_outputs(out: Path, seed: int, records: Mapping[str, Record]) -> None:
    """Write ``headfinal.json`` and ``headfinal.md`` of a seed's folder from its records.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_outputs(Path(tmp), 42, {})
    ...     print(sorted(path.name for path in Path(tmp).iterdir()), read_grids(Path(tmp) / RECORDS_FILE, 42))
    ['headfinal.json', 'headfinal.md'] {}
    """
    write_records(out / RECORDS_FILE, seed, records.values())
    (out / PAGE_FILE).write_text(page(records.values(), seed))


def run(bridge: TransformerBridge, seed: int, out: Path, contrasts: Sequence[str] = CONTRAST_NAMES, variants: Sequence[str] = VARIANTS,
        directions: Sequence[str] = DIRECTIONS, offsets: Sequence[int] = OFFSETS, n_pairs: int = N_PAIRS, verbose: bool = True) -> dict[str, Record]:
    """Run the requested grids on a loaded model and write every output of the seed.

    Parameters
    ----------
    bridge : TransformerBridge
        The model of ``seed`` (``closuregrid.load_seed``).
    seed : int
    out : Path
        Folder of the outputs; created when missing.
    contrasts, variants, directions : Sequence[str]
    offsets : Sequence[int]
    n_pairs : int
    verbose : bool
        Print one line per grid, with its time.

    Returns
    -------
    dict[str, Record]
        Name -> record of every grid now in ``out / "headfinal.json"``.

    Raises
    ------
    ValueError
        When ``out`` holds the ``headfinal.json`` of another seed.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:  # doctest: +SKIP
    ...     records = run(load_seed(42), 42, Path(tmp), ["C1"], ["bare"], ["adj_into_verb"], [0], verbose=False)
    ...     print(sorted(path.name for path in Path(tmp).iterdir()))
    ['headfinal.json', 'headfinal.md', 'headfinal_C1_bare_adj_into_verb_offset0.npz', 'headfinal_C1_bare_adj_into_verb_offset0.png']
    """
    records = read_grids(out / RECORDS_FILE, seed)
    wanted = [(name, variant, direction, offset) for name in contrasts for variant in variants for direction in directions for offset in offsets]
    for done, (name, variant, direction, offset) in enumerate(wanted, start=1):
        start = time.perf_counter()
        grid = head_final_grid(bridge, name, variant, direction, offset, n_pairs)
        ran = time.perf_counter()
        rec = record(grid, seed)
        save_arrays(grid, out / rec["arrays"])
        draw(rec, out / rec["figure"])
        records[rec["name"]] = rec
        write_outputs(out, seed, records)
        if verbose:
            print(f"[{done}/{len(wanted)}] head-final {rec['name']}: {rec['kept_text']}{'' if rec['reported'] else ' (not reported)'}; "
                  f"runs {ran - start:.1f} s, files {time.perf_counter() - ran:.1f} s", flush=True)
    if not wanted:
        write_outputs(out, seed, records)
    return read_grids(out / RECORDS_FILE, seed)


def main(argv: Sequence[str] | None = None) -> None:
    """Load the checkpoint of a seed, run the head-final grids and write the arrays, the figures, the records and the page.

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
    print(f"{len(records)} grids in {out / RECORDS_FILE}; {time.perf_counter() - start:.0f} s in all")
    print(out / PAGE_FILE)


if __name__ == "__main__":
    main()
