"""Path patching of Experiment 5 on one seed, by Experiment 4's rule: every contrast, variant, direction and offset. CPU.

    uv run python experiments/exp5/run_closure_paths.py --seed 42
    uv run python experiments/exp5/run_closure_paths.py --seed 43 --contrasts C1 C3 --variants bare --offsets 0

loads the checkpoint of the seed once and writes, under ``results/seed<seed>/``,

    paths_<contrast>_<variant>_<direction>_offset<o>.npz            the per-pair arrays of every patch of the grid
    paths_<contrast>_<variant>_<direction>_offset0_m2.png           P-M2, the receiver map: the node patches of the initial receivers
    paths_<contrast>_<variant>_<direction>_offset0_m2_edges.png     P-M2, the edge patches of the receivers that reach partial
    paths_<contrast>_<variant>_<direction>_offset0_m1.png           P-M1, the same two figures, where the contrast reports M1
    paths_<contrast>_<variant>_<direction>_offset0_m1_edges.png
    paths.json                                                      the record of every grid of the seed
    paths.md                                                        offset 0 grid by grid, the other offsets, the checks

P-M2 is scored by M2 at the original's M2 reading position, P-M1 by M1 at the shared verb (``closurepaths``). At offset 0
the explorations are full: node patches, joint node patches, the score decomposition of every K receiver, edge patches
of every receiver whose node patch reaches partial, and the recursion. At the other offsets only the node and joint
patches are run, and no figure is drawn. A grid with fewer than 16 kept pairs is not an error: its record states the
kept count and holds no number. A figure that an earlier run of the same grid left in the folder and that the grid's new
record does not name (an edge drawing when no receiver is edge-patched any more) is deleted.

``paths.json`` and ``paths.md`` are written again after every grid, so a run that stops part-way leaves the records of
every grid it finished. ``--out DIR`` writes into another folder; when it already holds a ``paths.json`` of the same
seed, the grids of this run replace those of the same name and the others stay. The value of the residual grid with the
whole head-initial side swapped, shown beside "everything together", is read from ``results/seed<seed>/prefix_check.json``
(``--prefix-check FILE`` for another place); without that file the comparison is left out.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from experiments.exp5.closuregrid import load_seed
from experiments.exp5.closurepaths import closure_paths
from experiments.exp5.config import CONTRAST_NAMES, DIRECTIONS, N_PAIRS, OFFSETS, RESULTS, SEEDS, VARIANTS
from experiments.exp5.pathsreport import PAGE_FILE, PATHS_FILE, Record, draw, page, read_paths, record, remove_stale_figures, save_arrays, write_paths

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

PREFIX_CHECK_FILE: str = "prefix_check.json"
"""Name of the file of ``run_prefix_check.py`` in a seed's folder."""


def seed_folder(seed: int) -> Path:
    """Where the path patching of a seed is written by default: the folder of the seed's residual grids.

    Examples
    --------
    >>> seed_folder(43).relative_to(RESULTS).as_posix()
    'seed43'
    """
    return RESULTS / f"seed{seed}"


def prefix_checks(path: Path, seed: int) -> dict[str, Any]:
    """The checks of a ``prefix_check.json`` by ``<contrast>_<variant>_<direction>``; empty when the file does not
    exist or is of another seed.

    Examples
    --------
    >>> prefix_checks(Path("no/such/prefix_check.json"), 42)
    {}
    """
    if not path.is_file():
        return {}
    stored = json.loads(path.read_text())
    return stored["checks"] if stored.get("seed") == seed and stored.get("offset") == 0 else {}


def write_records(out: Path, seed: int, records: Mapping[str, Record]) -> None:
    """Write ``paths.json`` and ``paths.md`` of a seed's folder from its records.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_records(Path(tmp), 42, {})
    ...     print(sorted(path.name for path in Path(tmp).iterdir()), read_paths(Path(tmp) / PATHS_FILE, 42))
    ['paths.json', 'paths.md'] {}
    """
    write_paths(out / PATHS_FILE, seed, records.values())
    (out / PAGE_FILE).write_text(page(records.values(), seed))


def run(bridge: TransformerBridge, seed: int, out: Path, contrasts: Sequence[str] = CONTRAST_NAMES, variants: Sequence[str] = VARIANTS,
        directions: Sequence[str] = DIRECTIONS, offsets: Sequence[int] = OFFSETS, n_pairs: int = N_PAIRS,
        prefix: Mapping[str, Any] | None = None, verbose: bool = True) -> dict[str, Record]:
    """Run the path patching of the requested grids on a loaded model and write every output of the seed.

    After each grid its arrays and figures are written, and then ``paths.json`` and ``paths.md`` again
    (:func:`write_records`), so the folder is consistent whenever the run stops.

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
    prefix : Mapping[str, Any], optional
        The checks of the seed's ``prefix_check.json`` (:func:`prefix_checks`).
    verbose : bool
        Print one line per grid, with its time.

    Returns
    -------
    dict[str, Record]
        Name -> record of every grid now in ``out / "paths.json"``.

    Raises
    ------
    ValueError
        When ``out`` holds the ``paths.json`` of another seed.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:  # doctest: +SKIP
    ...     records = run(load_seed(42), 42, Path(tmp), ["C1"], ["bare"], ["adj_into_verb"], [0], verbose=False)
    ...     print(sorted(path.name for path in Path(tmp).iterdir())[:2], records["C1_bare_adj_into_verb_offset0"]["kept_text"])
    ['paths.json', 'paths.md'] 64 of 64 pairs translated
    """
    records = read_paths(out / PATHS_FILE, seed)
    wanted = [(name, variant, direction, offset) for name in contrasts for variant in variants for direction in directions for offset in offsets]
    for done, (name, variant, direction, offset) in enumerate(wanted, start=1):
        start = time.perf_counter()
        paths = closure_paths(bridge, name, variant, direction, offset, n_pairs)
        patched = time.perf_counter()
        rec = record(paths, seed, (prefix or {}).get(f"{name}_{variant}_{direction}"))
        save_arrays(paths, out / rec["arrays"])
        draw(rec, out)
        remove_stale_figures(rec, out)  # of an earlier run of this grid: an edge drawing the record does not name any more
        records[rec["name"]] = rec
        write_records(out, seed, records)
        if verbose:
            counts = "" if not rec["reported"] else "; " + ", ".join(
                f"P-{key.upper()} {len(ex['nodes'])} node, {len(ex['joints'])} joint, {sum(len(node['edges'] or []) for node in ex['nodes'])} edge patches"
                for key, ex in (("m2", rec["m2"]), ("m1", rec["m1"]["exploration"])) if ex is not None)
            print(f"[{done}/{len(wanted)}] {rec['name']}: {rec['kept_text']}{'' if rec['reported'] else ' (not reported)'}{counts}; "
                  f"patching {patched - start:.1f} s, files {time.perf_counter() - patched:.1f} s", flush=True)
    if not wanted:
        write_records(out, seed, records)
    return read_paths(out / PATHS_FILE, seed)


def main(argv: Sequence[str] | None = None) -> None:
    """Load the checkpoint of a seed, run the path patching and write the arrays, the figures, the records and the page.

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
    parser.add_argument("--prefix-check", type=Path, default=None, metavar="FILE",
                        help="the seed's prefix_check.json (default results/seed<seed>/prefix_check.json)")
    args = parser.parse_args(argv)
    import torch

    torch.set_num_threads(2)
    out = args.out if args.out is not None else seed_folder(args.seed)
    prefix = prefix_checks(args.prefix_check if args.prefix_check is not None else seed_folder(args.seed) / PREFIX_CHECK_FILE, args.seed)
    start = time.perf_counter()
    bridge = load_seed(args.seed)
    print(f"seed {args.seed} loaded in {time.perf_counter() - start:.1f} s", flush=True)
    records = run(bridge, args.seed, out, args.contrasts, args.variants, args.directions, args.offsets, args.pairs, prefix)
    print(f"{len(records)} grids in {out / PATHS_FILE}; {time.perf_counter() - start:.0f} s in all")
    print(out / PAGE_FILE)


if __name__ == "__main__":
    main()
