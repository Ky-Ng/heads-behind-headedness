"""Tests of training/README.md: its file table is complete, its tables are the ones the code writes, its numbers the constants."""

from __future__ import annotations

from pathlib import Path

from training import config
from training.evaluation import exact_match_table, read_rows
from training.model import ARCHITECTURES, build_model
from training.optim import learning_rate
from training.sweep import best_seed_table, mean_over_seeds_table, per_seed_table, run_scores

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "training"
README = (PACKAGE / "README.md").read_text()


def section(title: str) -> str:
    start = README.index(title)
    end = README.find("\n## ", start + len(title))
    return README[start:end if end != -1 else None]


def test_file_table_lists_every_file() -> None:
    table = section("## Files")
    files = [path for path in PACKAGE.rglob("*") if path.is_file() and "__pycache__" not in path.parts]
    for path in files:
        if path.name not in ("README.md", "__init__.py"):
            assert f"`{path.relative_to(PACKAGE).as_posix()}`" in table or f"`{path.name}`" in table, path.name
    assert "`results/sweep/final_step_metrics.csv`" in table and "Data only." in table


def test_commands_are_documented() -> None:
    commands = section("## Commands")
    for script in ("run_train.py", "run_evaluate.py", "run_results.py"):
        assert f"uv run python src/training/{script}" in commands
    # slurm/run_gpu.sbatch ends in `uv run --no-sync python "$@"`: it is given the script, not a command
    assert "\nsbatch slurm/run_gpu.sbatch src/training/run_train.py\n" in commands
    assert "sbatch slurm/run_gpu.sbatch uv" not in README
    launcher = (PACKAGE.parents[1] / "slurm" / "run_gpu.sbatch").read_text()
    assert 'uv run --no-sync python "$@"' in launcher
    assert "uv run pytest tests/training src/training" in commands
    for mixture in ("00_22", "00_11_22", "00_02_12_22", "00_02_12_21_22", "00_02_12_20_21_22"):
        assert f"`{mixture}`" in commands
    assert all(f"`{name}`" in commands for name in ARCHITECTURES)


def test_sections_follow_the_paragraphs_of_sec_3_2() -> None:
    headings = [line for line in README.splitlines() if line.startswith("## ")]
    assert [heading.split(" (")[0] for heading in headings] == [
        "## Files", "## Commands", "## Data", "## Objective", "## Architecture", "## Optimisation", "## Evaluation",
        "## Seeds and the sweep", "## Stored results of the sweep", "## Equality with the research code"]


def test_numbers_in_the_text_are_the_constants() -> None:
    architecture = section("## Architecture")
    assert f"{sum(p.numel() for p in build_model().parameters()):,}" in architecture
    assert f"| Hidden size, MLP size | {config.D_MODEL}, {config.D_MLP} |" in architecture
    optimisation = section("## Optimisation")
    assert f"| Learning rate, betas | 1e-3, {config.ADAM_BETAS} |" in optimisation and config.LEARNING_RATE == 1e-3
    assert f"| Batch size, steps | {config.BATCH_SIZE}, {config.TOTAL_STEPS:,} |" in optimisation
    assert f"global norm {config.GRAD_CLIP}" in optimisation
    assert "The first update uses 1e-6" in optimisation and learning_rate(0) == 1e-6
    assert "and the last 4e-8" in optimisation and learning_rate(config.TOTAL_STEPS - 1) == 4e-8
    evaluation = section("## Evaluation")
    assert f"Every {config.EVAL_EVERY:,} steps" in evaluation


def test_evaluation_table_is_the_tracked_result() -> None:
    rows = read_rows(PACKAGE / "results" / "evaluation" / "exact_match_by_frame.csv")
    table = exact_match_table(rows).splitlines()
    expected = table[:2] + [line for line in table[2:] if "_select" not in line]
    shown = [line for line in section("## Evaluation").splitlines() if line.startswith("|")]
    assert shown == expected


def test_sweep_tables_are_the_tracked_results() -> None:
    scores = run_scores(read_rows(PACKAGE / "results" / "sweep" / "final_step_metrics.csv"))
    text = section("## Seeds and the sweep")
    for table in (mean_over_seeds_table(scores), per_seed_table(scores), best_seed_table(scores)):
        assert table in text
        assert table in (PACKAGE / "results" / "sweep" / "sweep.md").read_text()


def test_tokenizer_and_select_half_are_described() -> None:
    assert "<unk>" in section("## Architecture")                         # the tokenizer.json entry
    assert "no\ncode uses the `_select` half" in section("## Evaluation")

