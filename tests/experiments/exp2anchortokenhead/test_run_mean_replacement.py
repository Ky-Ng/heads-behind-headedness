"""Tests of ``run_mean_replacement.py`` and of its tracked results (Sec 5, the "necessity" experiment).

The reference numbers are those of the research code's stored run for seed 42 (condition
``L1H0|english|all|mean|same``): 3,647 of 7,040 sentences, exact match 0.401 on the 86 trained frames and 0.938 on
the 24 held-out frames.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.exp2anchortokenhead import run_mean_replacement
from experiments.exp2anchortokenhead.config import RESULTS
from experiments.exp2anchortokenhead.tables import REPLACEMENT_FIELDS

COMMAND = "uv run python experiments/exp2anchortokenhead/run_mean_replacement.py"

BY_CONSTRUCTION = {"(0,0)": (64, 64), "(0,1)": (192, 192), "(0,2)": (0, 384), "(1,0)": (192, 192), "(1,1)": (551, 576),
                   "(1,2)": (0, 1152), "(2,0)": (314, 384), "(2,1)": (949, 1152), "(2,2)": (807, 2304),
                   "intransitive (0)": (64, 64), "intransitive (1)": (192, 192), "intransitive (2)": (322, 384)}
"""Construction -> (exact match, recipients), recounted from the research code's stored run."""


def tracked() -> list[dict[str, str]]:
    with (RESULTS / "mean_replacement.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_docstring_opens_with_the_command_and_its_run_time():
    lines = run_mean_replacement.__doc__.splitlines()
    assert "CPU, about" in lines[0] and COMMAND in [line.strip() for line in lines[2:5]]


def test_script_runs_by_path():
    path = Path(run_mean_replacement.__file__)
    shown = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True, check=True).stdout
    assert COMMAND in shown and "--checkpoint" in shown and "--bank" in shown and "--out" in shown


def test_tracked_counts():
    rows = tracked()
    assert len(rows) == 110 and tuple(rows[0]) == REPLACEMENT_FIELDS
    assert all(row["n_drawn"] == row["n_recipients"] == "64" for row in rows)  # the unpatched control: every sentence is translated
    total = lambda chosen: (sum(int(r["n_correct"]) for r in chosen), sum(int(r["n_recipients"]) for r in chosen))  # noqa: E731
    assert total(rows) == (3647, 7040)
    assert total([r for r in rows if r["split"] == "trained"]) == (2206, 5504)
    assert total([r for r in rows if r["split"] == "held out"]) == (1441, 1536)
    assert round(2206 / 5504, 3) == 0.401 and round(1441 / 1536, 3) == 0.938
    assert {c: total([r for r in rows if r["construction"] == c]) for c in BY_CONSTRUCTION} == BY_CONSTRUCTION


def test_tracked_page_states_the_counts():
    page = (RESULTS / "mean_replacement.md").read_text()
    assert "| trained | 86 | 5504 | 5504 | 2206 / 5504 (0.4008) |" in page
    assert "| held out | 24 | 1536 | 1536 | 1441 / 1536 (0.9382) |" in page
    assert "| all | 110 | 7040 | 7040 | 3647 / 7040 (0.5180) |" in page
    assert "| (0,2) | trained | 6 | 384 | 0 / 384 (0.0000) |" in page and "| (1,2) | trained | 18 | 1152 | 0 / 1152 (0.0000) |" in page
    assert COMMAND in page


@pytest.mark.checkpoint
@pytest.mark.slow
def test_main_reproduces_the_tracked_results(checkpoint, bank_path, tmp_path):
    run_mean_replacement.main(["--checkpoint", str(checkpoint), "--bank", str(bank_path), "--out", str(tmp_path)])
    for name in ("mean_replacement.csv", "mean_replacement.md"):
        assert (tmp_path / name).read_text() == (RESULTS / name).read_text()
