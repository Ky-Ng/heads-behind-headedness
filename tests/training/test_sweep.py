"""Tests of training/sweep.py: the tables of the sweep of Sec 3.2 from the stored final-step metrics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from grammar.constructions import PAPER_MIXTURE, SWEEP_MIXTURES
from training.evaluation import read_rows, write_rows
from training.train import METRICS_COLUMNS
from training.sweep import (
    PER_RUN_COLUMNS, SWEEP_COLUMNS, TABLE_SPLITS, best_seed, best_seed_table, collect_runs, final_step_rows,
    held_out_constructions, held_out_mean, mean_over_seeds_table, mixture_label, per_run_rows, per_seed_table, run_scores,
    sweep_report,
)

SWEEP = Path(__file__).resolve().parents[2] / "src" / "training" / "results" / "sweep"
STORED = SWEEP / "final_step_metrics.csv"

# Provenance of the stored file. It is what this repository's code (`run_results.py --runs DIR --out
# src/training/results/sweep`) writes from the metrics.csv of the 50 runs of the research repository. That repository keeps
# one training experiment per training mixture under its src/training/, each with the ten runs
# artifacts/<architecture>-s<seed>/metrics.csv (two architectures, seeds 42 to 46, trained on GPUs on 2026-11-08 and
# 2026-11-09, every run marked finished at step 75000); DIR held links to those 50 files in the layout
# <mixture name>/<architecture>-s<seed>/metrics.csv. The research repository's own aggregation script gives the same
# 500 (run, split) numbers to within 2.3e-16.
#
# Final-step exact match in percent, mean of five seeds, as printed by the research repository:
# for the two largest mixtures in its SWEEP_RESULTS.md files, for all five in a table recomputed from the metrics
# files with awk. Keys: (mixture, architecture); values: split -> percent.
RESEARCH_MEANS = {
    ("00_22", "gpt2-4l2h256d"): {"subj0_obj1": 0.1, "subj1_obj0": 0.7, "subj1_obj1": 0.0, "subj2_obj0": 37.4, "intransitive_subj1": 11.3,
                                 "subj0_obj2": 0.0, "subj1_obj2": 0.0, "subj2_obj1": 0.0},
    ("00_22", "gpt2-4l4h256d"): {"subj0_obj1": 1.7, "subj1_obj0": 0.1, "subj1_obj1": 0.0, "subj2_obj0": 25.7, "intransitive_subj1": 13.2,
                                 "subj2_obj1": 0.6},
    ("00_11_22", "gpt2-4l2h256d"): {"subj0_obj1": 22.7, "subj1_obj0": 86.0, "subj2_obj0": 27.6, "intransitive_subj1": 98.7,
                                    "subj0_obj2": 0.0, "subj1_obj2": 0.6, "subj2_obj1": 5.7},
    ("00_11_22", "gpt2-4l4h256d"): {"subj0_obj1": 12.6, "subj1_obj0": 76.8, "subj2_obj0": 15.0, "intransitive_subj1": 100.0},
    ("00_02_12_22", "gpt2-4l2h256d"): {"subj0_obj1": 10.2, "subj1_obj0": 90.2, "subj1_obj1": 1.8, "subj2_obj0": 47.7,
                                       "intransitive_subj1": 98.3, "subj2_obj1": 2.2},
    ("00_02_12_22", "gpt2-4l4h256d"): {"subj0_obj1": 5.2, "subj1_obj0": 78.3, "subj1_obj1": 0.2, "subj2_obj0": 42.4, "intransitive_subj1": 99.4},
    ("00_02_12_21_22", "gpt2-4l2h256d"): {"dev": 100.0, "subj1_obj1": 88.2, "subj0_obj1": 71.3, "subj1_obj0": 89.2, "subj2_obj0": 81.6,
                                          "intransitive_subj1": 90.8, "rc_rc_rc_matrix_subject": 0.0, "rc_rc_rc_matrix_object": 0.1,
                                          "rc_rc_rc_matrix_both": 0.0},
    ("00_02_12_21_22", "gpt2-4l4h256d"): {"dev": 100.0, "subj1_obj1": 100.0, "subj0_obj1": 85.3, "subj1_obj0": 96.6, "subj2_obj0": 86.8,
                                          "intransitive_subj1": 97.0, "rc_rc_rc_matrix_subject": 0.0, "rc_rc_rc_matrix_object": 0.0,
                                          "rc_rc_rc_matrix_both": 0.0},
    ("00_02_12_20_21_22", "gpt2-4l2h256d"): {"subj0_obj1": 83.7, "subj1_obj0": 100.0, "subj1_obj1": 95.3, "intransitive_subj1": 99.8},
    ("00_02_12_20_21_22", "gpt2-4l4h256d"): {"subj0_obj1": 76.7, "subj1_obj0": 99.6, "subj1_obj1": 100.0, "intransitive_subj1": 96.6},
}
# "Per run" table of the research repository's SWEEP_RESULTS.md for the paper's mixture, final step, in percent:
# (1,1), (0,1), (1,0), (2,0), intransitive (1) of the five gpt2-4l2h256d runs.
RESEARCH_RUNS = {
    42: (100.0, 95.7, 100.0, 95.5, 100.0),
    43: (99.8, 53.1, 86.1, 67.5, 92.6),
    44: (99.9, 85.5, 99.3, 99.6, 100.0),
    45: (41.1, 29.5, 63.9, 93.5, 61.8),
    46: (100.0, 92.8, 96.6, 51.8, 99.6),
}
PAPER = "00_02_12_21_22"


@pytest.fixture(scope="module")
def scores() -> dict:
    return run_scores(read_rows(STORED))


def test_stored_file_holds_the_50_runs_at_the_last_step() -> None:
    rows = read_rows(STORED)
    assert SWEEP_COLUMNS == ("mixture", "architecture", "seed", "step", "subset", "offset", "n", "exact_match", "token_accuracy")
    assert tuple(rows[0]) == SWEEP_COLUMNS
    runs = Counter((row["mixture"], row["architecture"], int(row["seed"])) for row in rows)
    assert set(runs) == {(mixture, architecture, seed) for mixture in SWEEP_MIXTURES
                         for architecture in ("gpt2-4l2h256d", "gpt2-4l4h256d") for seed in (42, 43, 44, 45, 46)}
    assert {row["step"] for row in rows} == {"75000"}
    assert {row["offset"] for row in rows} == {"0", "50", "99"}
    # evaluation sets per mixture x 3 offsets: fewer trained constructions leave more held-out sets
    assert {mixture: runs[mixture, "gpt2-4l2h256d", 42] for mixture in SWEEP_MIXTURES} == {
        "00_22": 69, "00_11_22": 63, "00_02_12_22": 57, "00_02_12_21_22": 51, "00_02_12_20_21_22": 45}
    assert len(rows) == 10 * (69 + 63 + 57 + 51 + 45)


def test_final_step_rows_pool_the_frames_of_the_last_evaluation() -> None:
    metrics = [
        {"step": "2500", "subset": "dev", "frame_id": "F001", "offset": "0", "n": "24", "exact_match": "0.0", "token_accuracy": "0.0"},
        {"step": "75000", "subset": "dev", "frame_id": "F001", "offset": "0", "n": "24", "exact_match": "1.0", "token_accuracy": "1.0"},
        {"step": "75000", "subset": "dev", "frame_id": "F002", "offset": "0", "n": "8", "exact_match": "0.5", "token_accuracy": "0.75"},
        {"step": "75000", "subset": "dev", "frame_id": "F001", "offset": "50", "n": "24", "exact_match": "0.25", "token_accuracy": "0.5"},
    ]
    assert final_step_rows(metrics) == [
        {"step": 75_000, "subset": "dev", "offset": 0, "n": 32, "exact_match": 28 / 32, "token_accuracy": 30 / 32},
        {"step": 75_000, "subset": "dev", "offset": 50, "n": 24, "exact_match": 0.25, "token_accuracy": 0.5}]


def test_collect_runs_reads_the_layout_of_run_train_and_skips_unfinished_runs(tmp_path: Path) -> None:
    def metrics(step: int) -> list[dict]:
        return [{"step": step, "subset": "dev", "frame_id": "F001", "offset": 0, "n": 2, "exact_match": 1.0, "token_accuracy": 1.0}]
    for run, step in (("00_02_12_21_22/gpt2-4l4h256d-s42", 75_000), ("00_02_12_21_22/gpt2-4l2h256d-s43", 75_000),
                      ("00_22/gpt2-4l2h256d-s42", 75_000), ("00_22/gpt2-4l2h256d-s44", 20_000)):      # the last stopped early
        write_rows(tmp_path / run / "metrics.csv", metrics(step), METRICS_COLUMNS)
    rows = collect_runs(tmp_path)
    assert [tuple(row) for row in rows] == [SWEEP_COLUMNS] * 3
    assert [(row["mixture"], row["architecture"], row["seed"]) for row in rows] == [
        ("00_22", "gpt2-4l2h256d", 42), ("00_02_12_21_22", "gpt2-4l2h256d", 43), ("00_02_12_21_22", "gpt2-4l4h256d", 42)]


def test_scores_use_the_report_half_and_the_mean_over_offsets(scores: dict) -> None:
    rows = [row for row in read_rows(STORED) if (row["mixture"], row["architecture"], row["seed"]) == (PAPER, "gpt2-4l2h256d", "42")]
    report = [float(row["exact_match"]) for row in rows if row["subset"] == "subj0_obj1_report"]
    assert [round(value * 1002) for value in report] == [926, 977, 975]                       # offsets 0, 50, 99
    assert scores[PAPER, "gpt2-4l2h256d", 42]["subj0_obj1"] == pytest.approx(sum(report) / 3)
    assert set(scores[PAPER, "gpt2-4l2h256d", 42]) == {
        "dev", "subj1_obj1", "subj0_obj1", "subj1_obj0", "subj2_obj0", "intransitive_subj1",
        "rc_rc_rc_matrix_subject", "rc_rc_rc_matrix_object", "rc_rc_rc_matrix_both"}
    assert len(scores) == 50


def test_paper_model_numbers(scores: dict) -> None:
    """Seed 42 of the paper's mixture and architecture: the 'near-ceiling generalization' of Sec 3.2."""
    score = scores[PAPER, "gpt2-4l2h256d", 42]
    assert {split: round(100 * score[split], 2) for split in ("subj1_obj1", "subj0_obj1", "subj1_obj0", "subj2_obj0")} == {
        "subj1_obj1": 99.97, "subj0_obj1": 95.74, "subj1_obj0": 99.97, "subj2_obj0": 95.48}
    assert score["dev"] == 1.0 and score["intransitive_subj1"] == 1.0
    assert round(100 * held_out_mean(score, PAPER_MIXTURE), 2) == 97.79


def test_means_over_seeds_equal_the_research_repository(scores: dict) -> None:
    for (mixture, architecture), expected in RESEARCH_MEANS.items():
        group = [score for (m, a, _), score in scores.items() if (m, a) == (mixture, architecture)]
        assert len(group) == 5
        got = {split: round(100 * sum(score[split] for score in group) / 5, 1) for split in expected}
        assert got == expected, (mixture, architecture)


def test_runs_of_the_paper_mixture_equal_the_research_repository(scores: dict) -> None:
    splits = ("subj1_obj1", "subj0_obj1", "subj1_obj0", "subj2_obj0", "intransitive_subj1")
    for seed, expected in RESEARCH_RUNS.items():
        assert tuple(round(100 * scores[PAPER, "gpt2-4l2h256d", seed][split], 1) for split in splits) == expected


def test_structure_generalization_to_depth_3_fails_in_every_run(scores: dict) -> None:
    """Sec 3.2: generalizing 'to deeper nested relative clauses (e.g. train on (2,2) and evaluate on (3,2))' was unsuccessful."""
    depth3 = [score[split] for score in scores.values() for split in score if split.startswith("rc_rc_rc_matrix_")]
    assert len(depth3) == 150 and max(depth3) < 0.003
    assert all(score["dev"] > 0.999 for score in scores.values())


def test_seed_42_has_the_best_final_checkpoint_of_the_paper_runs(scores: dict) -> None:
    assert best_seed(scores, PAPER, "gpt2-4l2h256d") == 42
    means = {seed: round(100 * held_out_mean(scores[PAPER, "gpt2-4l2h256d", seed], PAPER_MIXTURE), 2) for seed in (42, 43, 44, 45, 46)}
    assert means == {42: 97.79, 43: 76.62, 44: 96.08, 45: 57.01, 46: 85.30}
    minima = {seed: min(scores[PAPER, "gpt2-4l2h256d", seed][split] for split in ("subj1_obj1", "subj0_obj1", "subj1_obj0", "subj2_obj0"))
              for seed in means}
    assert max(minima, key=minima.get) == 42 and round(100 * minima[42], 2) == 95.48           # also the best worst construction
    # near-ceiling for the chosen seed, not for the mean of the five seeds
    assert round(sum(means.values()) / 5, 1) == 82.6


def test_held_out_constructions() -> None:
    assert held_out_constructions(PAPER_MIXTURE) == ((0, 1), (1, 0), (1, 1), (2, 0))
    assert held_out_constructions(SWEEP_MIXTURES["00_22"]) == ((0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1))
    assert held_out_mean({"subj0_obj1": 0.2, "subj1_obj0": 0.4, "subj1_obj1": 0.6, "subj2_obj0": 0.8, "intransitive_subj1": 0.0},
                         PAPER_MIXTURE) == pytest.approx(0.5)


def test_labels_and_columns() -> None:
    assert mixture_label("00_22") == "{(0,0), (2,2)}"
    assert mixture_label("00_02_12_20_21_22") == "{(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)}"
    assert TABLE_SPLITS == ("dev", "subj0_obj0", "subj0_obj1", "subj0_obj2", "subj1_obj0", "subj1_obj1", "subj1_obj2",
                            "subj2_obj0", "subj2_obj1", "subj2_obj2", "intransitive_subj1",
                            "rc_rc_rc_matrix_subject", "rc_rc_rc_matrix_object", "rc_rc_rc_matrix_both")


def test_tables(scores: dict) -> None:
    means = mean_over_seeds_table(scores).splitlines()
    assert len(means) == 2 + 10
    assert means[8] == ("| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 71.3 | trained | 89.2 | 88.2 "
                        "| trained | 81.6 | trained | trained | 90.8 | 0.0 | 0.1 | 0.0 |")
    per_seed = per_seed_table(scores).splitlines()
    assert per_seed[0] == ("| Architecture | Seed | training frames | (1,1) | (0,1) | (1,0) | (2,0) | intransitive (1) | depth 3, subject "
                           "| depth 3, object | depth 3, both | Held-out mean | Held-out minimum |")
    assert per_seed[2] == "| gpt2-4l2h256d | 42 | 100.00 | 99.97 | 95.74 | 99.97 | 95.48 | 100.00 | 0.00 | 0.22 | 0.00 | 97.79 | 95.48 |"
    assert len(per_seed) == 2 + 10
    best = best_seed_table(scores).splitlines()
    assert best[8] == "| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 97.79 | 76.62 | 96.08 | 57.01 | 85.30 | 42 |"


def test_per_run_rows_are_the_tracked_file(scores: dict) -> None:
    rows = per_run_rows(scores)
    assert len(rows) == 50 and all(tuple(row) == PER_RUN_COLUMNS for row in rows)
    assert PER_RUN_COLUMNS == ("mixture", "architecture", "seed", *TABLE_SPLITS, "held_out_mean")
    paper = next(row for row in rows if (row["mixture"], row["architecture"], row["seed"]) == (PAPER, "gpt2-4l2h256d", 42))
    assert paper["subj0_obj0"] == "" and paper["subj2_obj2"] == ""        # trained constructions have no held-out score
    assert round(100 * paper["subj2_obj0"], 2) == 95.48 and round(100 * paper["held_out_mean"], 2) == 97.79
    assert read_rows(SWEEP / "per_run.csv") == [{key: str(value) for key, value in row.items()} for row in rows]


def test_sweep_report_is_the_tracked_file(scores: dict) -> None:
    text = sweep_report(read_rows(STORED))
    assert text == (SWEEP / "sweep.md").read_text()
    assert "50 runs, last step 75000." in text
    for table in (mean_over_seeds_table(scores), per_seed_table(scores), best_seed_table(scores)):
        assert table in text
    assert text.endswith("Seed with the highest held-out mean for the paper's mixture and architecture (gpt2-4l2h256d): 42.\n")


def test_sweep_report_without_a_run_of_the_paper_names_no_seed() -> None:
    rows = [row for row in read_rows(STORED) if row["mixture"] == "00_22"]
    text = sweep_report(rows)
    assert "10 runs, last step 75000." in text and "Seed with the highest held-out mean" not in text
    assert text.endswith("| {(0,0), (2,2)} | gpt2-4l4h256d | 6.93 | 7.94 | 2.20 | 1.99 | 1.03 | 43 |\n")
