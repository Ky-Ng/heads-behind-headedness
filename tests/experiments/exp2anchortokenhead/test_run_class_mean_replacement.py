"""Tests of ``run_class_mean_replacement.py`` and of its tracked results (Sec 5, the "shared across constructions" experiment).

The reference numbers are those of the research code's stored run for seed 42 (condition
``L1H0|english|all|centroid:clause|same``): 5,503 of 5,504 sentences of the 86 trained frames and 1,536 of 1,536 of
the 24 held-out frames.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.exp2anchortokenhead import run_class_mean_replacement
from experiments.exp2anchortokenhead.config import RESULTS
from experiments.exp2anchortokenhead.tables import REPLACEMENT_FIELDS

COMMAND = "uv run python experiments/exp2anchortokenhead/run_class_mean_replacement.py"


def tracked() -> list[dict[str, str]]:
    with (RESULTS / "class_mean_replacement.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_docstring_opens_with_the_command_and_its_run_time():
    lines = run_class_mean_replacement.__doc__.splitlines()
    assert "CPU, about" in lines[0] and COMMAND in [line.strip() for line in lines[2:5]]


def test_script_runs_by_path():
    path = Path(run_class_mean_replacement.__file__)
    shown = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True, check=True).stdout
    assert COMMAND in shown and "--checkpoint" in shown and "--bank" in shown and "--out" in shown


def test_tracked_counts():
    rows = tracked()
    assert len(rows) == 110 and tuple(rows[0]) == REPLACEMENT_FIELDS
    assert all(row["n_drawn"] == row["n_recipients"] == "64" for row in rows)
    held_out = [r for r in rows if r["split"] == "held out"]
    trained = [r for r in rows if r["split"] == "trained"]
    assert (len(held_out), len(trained)) == (24, 86)
    assert sum(int(r["n_correct"]) for r in held_out) == sum(int(r["n_recipients"]) for r in held_out) == 1536   # Sec 5: "1,536"
    assert (sum(int(r["n_correct"]) for r in trained), sum(int(r["n_recipients"]) for r in trained)) == (5503, 5504)
    assert [(r["frame_id"], r["construction"], r["n_correct"]) for r in rows if r["n_correct"] != "64"] == [("F130", "(2,2)", "63")]


def test_tracked_page_states_the_counts():
    page = (RESULTS / "class_mean_replacement.md").read_text()
    assert "| trained | 86 | 5504 | 5504 | 5503 / 5504 (0.9998) |" in page
    assert "| held out | 24 | 1536 | 1536 | 1536 / 1536 (1.0000) |" in page
    assert "| all | 110 | 7040 | 7040 | 7039 / 7040 (0.9999) |" in page
    assert "| (2,2) | trained | 36 | 2304 | 2303 / 2304 (0.9996) |" in page  # the one lost sentence does not round away
    assert "(1.0000)" not in "".join(line for line in page.splitlines() if "5503" in line or "7039" in line or "2303" in line)
    assert COMMAND in page


@pytest.mark.checkpoint
@pytest.mark.slow
def test_main_reproduces_the_tracked_results(checkpoint, bank_path, tmp_path):
    run_class_mean_replacement.main(["--checkpoint", str(checkpoint), "--bank", str(bank_path), "--out", str(tmp_path)])
    for name in ("class_mean_replacement.csv", "class_mean_replacement.md"):
        assert (tmp_path / name).read_text() == (RESULTS / name).read_text()
