"""Tests of grammar/README.md: the tables it shows are the ones in the code."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from grammar import lexicon
from grammar.constructions import INTRANSITIVE_CONSTRUCTIONS, TRANSITIVE_CONSTRUCTIONS, construction_label
from grammar.datasets import FILLED_COLUMNS, FRAME_COLUMNS, TRAIN_SAMPLE_COLUMNS, evaluation_sets
from grammar.frames import FRAMES, frames_by_split
from grammar.rules import TABLE_1, TABLE_4

README = (Path(__file__).resolve().parents[2] / "src" / "grammar" / "README.md").read_text()


def rule_rows(table: tuple) -> list[str]:
    def cell(symbols: tuple[str, ...]) -> str:
        return " ".join(symbols).replace("|", "\\|")
    return [f"| {r.lhs} | {cell(r.head_initial)} | {cell(r.head_final)} | {r.description} |" for r in table]


def section(title: str) -> str:
    start = README.index(title)
    end = README.find("\n#", start + len(title))
    return README[start:end if end != -1 else None]


def test_table_4_in_readme() -> None:
    lines = section("### Table 4").splitlines()
    assert [line for line in lines if line.startswith("| ")][1:] == rule_rows(TABLE_4)


def test_table_1_in_readme() -> None:
    lines = section("### Table 1").splitlines()
    assert [line for line in lines if line.startswith("| ")][1:] == rule_rows(TABLE_1)


def test_table_3_in_readme() -> None:
    classes = {
        "N": [sg for sg, _ in lexicon.NOUNS], "V_in": [sg for sg, _ in lexicon.V_IN_VERBS],
        "V_dp": [sg for sg, _ in lexicon.V_DP_VERBS], "Adj": lexicon.ADJECTIVES, "Adv": lexicon.ADVERBS,
        "Det (sg)": lexicon.DETERMINERS["sg"], "Det (pl)": lexicon.DETERMINERS["pl"], "REL": lexicon.RELATIVIZERS,
    }
    lines = section("### Table 3").splitlines()
    assert [line for line in lines if line.startswith("| ")][1:] == [
        f"| {name} | {len(words)} | {', '.join(words)} |" for name, words in classes.items()]


def test_construction_table_in_readme() -> None:
    counts = Counter(f.construction for f in FRAMES if f.depth <= 2)
    table = section("## Constructions, frames and training mixtures")
    for construction in (*TRANSITIVE_CONSTRUCTIONS, *INTRANSITIVE_CONSTRUCTIONS):
        row = next(line for line in table.splitlines() if line.startswith(f"| {construction_label(construction)} |"))
        frames = [f for f in FRAMES if f.depth <= 2 and f.construction == construction]
        assert row.split(" | ")[1] == str(counts[construction])
        assert frames[0].frame_id in row and frames[-1].frame_id in row
        split = frames[0].split
        assert ("train" in row.split(" | ")[3]) == (split == "train") and (split == "train" or f"`{split}`" in row)


def test_evaluation_set_table_in_readme() -> None:
    sets = evaluation_sets()
    table = section("## Data")
    for split, frames in frames_by_split().items():
        if split == "train":
            assert f"| `dev` | {len(frames)} | {len(sets['dev']) // len(frames)} | {len(sets['dev']):,} |" in table
            continue
        n = len(sets[f"{split}_select"])
        assert len(sets[f"{split}_report"]) == n
        assert f"| `{split}_select` / `_report` | {len(frames)} | {2 * n // len(frames)} | {n:,} / {n:,} |" in table


def test_every_csv_column_is_explained_in_readme() -> None:
    table = section("## Data")
    for column in (*FRAME_COLUMNS, *FILLED_COLUMNS, *TRAIN_SAMPLE_COLUMNS):
        assert f"`{column}`" in table, column


def test_readme_names_its_files_and_command() -> None:
    assert "## Files" in README and "uv run python src/grammar/run_generate.py" in README
