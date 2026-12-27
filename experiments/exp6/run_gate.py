"""The accuracy table of the finished runs and, with ``--gate``, the go/stop decision after the pilot.

    uv run python experiments/exp6/run_gate.py --gate       # exit code 0 = GO, 1 = STOP, 2 = a pilot run is missing

GO: every pilot seed has at least 98% exact match on trained constructions, and at least one has a mean of at least 90%
over the held-out constructions. Both at step 75,000, decay runs, mean over the position offsets.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiments.exp6.config import DECAY, DEFAULT_OUT, DISJOINT, GATE_HELD_OUT, GATE_TRAINED, HELD_OUT_SETS, PILOT_SEEDS
from experiments.exp6.run_submit import STAGES
from experiments.exp6.onerun import is_finished, run_dir
from training.config import TOTAL_STEPS
from training.evaluation import exact_match, markdown_table, mean_over_offsets, read_rows


def final_scores(folder: Path, step: int = TOTAL_STEPS) -> dict[str, float]:
    """Exact match of a run at ``step``, per evaluation set, mean over offsets."""
    rows = [{**row, "offset": int(row["offset"]), "n": int(row["n"]), "exact_match": float(row["exact_match"]),
             "token_accuracy": float(row["token_accuracy"])}
            for row in read_rows(folder / "metrics.csv") if int(row["step"]) == step]
    return {subset: mean_over_offsets(by_offset) for subset, by_offset in exact_match(rows).items()}


def held_out_mean(scores: dict[str, float]) -> float:
    """Mean over the held-out constructions, each weighted equally."""
    return sum(scores[subset] for subset in HELD_OUT_SETS) / len(HELD_OUT_SETS)


def passes(pilot: list[dict[str, float]]) -> bool:
    """The gate, from the final scores of the pilot's decay runs."""
    return all(scores["dev"] >= GATE_TRAINED for scores in pilot) and any(held_out_mean(scores) >= GATE_HELD_OUT for scores in pilot)


def main() -> None:
    """Print the table; decide the gate if asked."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    body = []
    for run in (run for runs in STAGES.values() for run in runs):
        folder = run_dir(args.out, run.vocabulary, run.seed, run.schedule)
        if is_finished(folder):
            scores = final_scores(folder)
            values = [scores["dev"], *(scores[subset] for subset in HELD_OUT_SETS), held_out_mean(scores)]
            body.append([run.vocabulary, str(run.seed), run.schedule, *(f"{100 * value:.1f}" for value in values)])
    table = markdown_table(["Vocabulary", "Seed", "Schedule", "Trained", "(0,1)", "(1,0)", "(1,1)", "(2,0)", "Held-out mean"], body)
    print(table)
    (args.out / "final_scores.md").write_text(table.rstrip() + "\n")
    if args.gate:
        folders = [run_dir(args.out, DISJOINT, seed, DECAY) for seed in PILOT_SEEDS]
        if not all(is_finished(folder) for folder in folders):
            print("a pilot run is not finished")
            sys.exit(2)
        go = passes([final_scores(folder) for folder in folders])
        print("GO" if go else "STOP")
        sys.exit(not go)


if __name__ == "__main__":
    main()
