"""Experiment 4 on the other seeds of the paper's sweep: the headline grids at the main offset, one row of numbers per seed.

    uv run python experiments/exp4/run_seed_grids.py                      # seeds 43-46, F007 and F010obj, offset 0
    uv run python experiments/exp4/run_seed_grids.py --seeds 43 44 --constructions F007

Writes ``results/seeds_grid.md`` and one heat map per seed, construction and direction
(``results/seed<seed>_<name>_<direction>_offset0.{png,pdf}``): per seed, construction and direction the kept pairs, the verdict, the carrying and
partial cells, and the two columns that matter (the source position and the prediction side by layer, plus the target
position). The checkpoints come from the Hub (``residualpatching.model.hub_checkpoint``; cached after the first
download). About a minute per seed and construction on 2 CPU threads.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp4.config import CARRIES, DIRECTIONS_RUN, MAIN_OFFSET, N_PAIRS, PARTIAL, RESULTS, construction_name
from experiments.exp4.residualgrid import GridRun, cells_above, draw, grid_run, verdict
from residualpatching.counterfactuals import OBJECT_PATH, SUBJECT_PATH
from residualpatching.model import hub_checkpoint, load_bridge

SEEDS: tuple[int, ...] = (43, 44, 45, 46)
"""The seeds of the paper's sweep that the paper did not analyse."""

HEADLINE: dict[str, tuple[str, bool, str]] = {"F007": ("F007", False, SUBJECT_PATH), "F010obj": ("F010", False, OBJECT_PATH)}
"""Construction name -> (frame, rc_adverb, noun_path) of the grids replicated across seeds."""


def columns(run: GridRun) -> str:
    """The source column, the target column and the prediction side of a grid, by layer, as one Markdown table row."""
    cells = []
    for position in (run.source_position, run.target_position, *range(run.sep, run.prediction_position + 1)):
        cells.append(" / ".join(f"{run.mean[site, position]:.2f}" for site in range(run.mean.shape[0])))
    return " | ".join(cells)


def seed_markdown(seed: int, runs: dict[str, dict[str, GridRun]]) -> str:
    """One section per seed: a table over constructions and directions."""
    out = [f"## seed {seed}", ""]
    for name, by_direction in runs.items():
        for direction, run in by_direction.items():
            side = ", ".join(str(p) for p in range(run.sep, run.prediction_position + 1))
            carrying = "; ".join(f"{c.position}/{c.site} {c.mean:.2f}" for c in cells_above(run, CARRIES)) or "none"
            partial = "; ".join(f"{c.position}/{c.site} {c.mean:.2f}" for c in cells_above(run, PARTIAL) if c.mean < CARRIES) or "none"
            out += [f"### {name} {direction} (kept {run.n_kept}/{len(run.keep)})", "",
                    f"Verdict: {verdict(run)}", "", f"Carrying: {carrying}", "", f"Partial: {partial}", "",
                    f"| source {run.source_position} (Emb / L0 / L1 / L2 / L3) | target {run.target_position} | prediction side {side} |", "|---|---|---|",
                    f"| {columns(run)} |", ""]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the headline grids on the other seeds and write ``seeds_grid.md``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--constructions", nargs="+", default=list(HEADLINE), choices=list(HEADLINE))
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR")
    parser.add_argument("--pairs", type=int, default=N_PAIRS)
    args = parser.parse_args(argv)
    sections = ["# Experiment 4 on the other seeds: headline grids at offset 0", "",
                "Same pairs as the seed-42 runs (the pair streams depend on the frame only), same thresholds. Pairs the seed mistranslates are left out.", ""]
    for seed in args.seeds:
        bridge = load_bridge(hub_checkpoint(seed))
        runs: dict[str, dict[str, GridRun]] = {}
        for name in args.constructions:
            frame, rc_adverb, noun_path = HEADLINE[name]
            assert construction_name(frame, rc_adverb, noun_path) == name
            runs[name] = {}
            for direction in DIRECTIONS_RUN:
                try:
                    runs[name][direction] = grid_run(bridge, frame, direction, MAIN_OFFSET, args.pairs, rc_adverb, noun_path)
                    print(draw(runs[name][direction], args.out / f"seed{seed}_{name}_{direction}_offset{MAIN_OFFSET}.png", f"seed {seed}, "), flush=True)
                except RuntimeError as error:  # too few pairs translated correctly
                    sections += [f"## seed {seed}", "", f"### {name} {direction}: not run, {error}", ""]
            runs[name] = {d: r for d, r in runs[name].items()}
        sections.append(seed_markdown(seed, {n: r for n, r in runs.items() if r}))
        print(f"seed {seed} done", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "seeds_grid.md"
    path.write_text("\n".join(sections).rstrip("\n") + "\n")
    print(path)


if __name__ == "__main__":
    main()
