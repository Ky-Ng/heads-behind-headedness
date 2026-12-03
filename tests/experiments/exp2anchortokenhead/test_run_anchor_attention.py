"""Tests of ``run_anchor_attention.py`` and of its tracked results (Sec 5, "Each token attends to its corresponding
anchor token").

``MOST_ATTENDED`` are the research code's numbers: its donor bank stores, for each of the 38,464 head-initial word
positions of the donor sentences, the position layer 1 head 0 attends to most and the anchor position; the counts
below are the rows in which the two are equal, by anchor class. This repository's code finds the same most-attended
position in every row.
"""

from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.exp2anchortokenhead import run_anchor_attention
from experiments.exp2anchortokenhead.config import ANCHOR_CLASSES, RESULTS
from experiments.exp2anchortokenhead.tables import ANCHOR_ATTENTION_FIELDS

COMMAND = "uv run python experiments/exp2anchortokenhead/run_anchor_attention.py"

MOST_ATTENDED = {"<bos>": (3520, 3520), "matrix verb": (6720, 6720), "matrix subject relativizer 1": (9152, 9152),
                 "matrix subject relativizer 2": (5632, 5632), "matrix object relativizer 1": (8320, 8320),
                 "matrix object relativizer 2": (2560, 5120)}
"""Anchor class -> (positions whose most-attended token is the anchor token, positions), research code's bank."""

CENTRE_EMBEDDED_OBJECT_STACKS = (
    "F046", "F049", "F050", "F054", "F057", "F058", "F080", "F082", "F085", "F086", "F089", "F090", "F102", "F104", "F107", "F108",
    "F111", "F112", "F118", "F120", "F122", "F124", "F127", "F128", "F131", "F132", "F135", "F136", "F139", "F140")
"""The 30 frames whose matrix object carries an object-gap relative clause with a second relative clause on its
subject (``N [N [...] V _]`` at the end of the frame)."""


def tracked() -> list[dict[str, str]]:
    with (RESULTS / "anchor_attention.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_docstring_opens_with_the_command_and_its_run_time():
    lines = run_anchor_attention.__doc__.splitlines()
    assert "CPU, about" in lines[0] and lines[2].strip() == COMMAND


def test_script_runs_by_path():
    path = Path(run_anchor_attention.__file__)
    shown = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True, check=True).stdout
    assert COMMAND in shown and "--checkpoint" in shown and "--out" in shown


def test_tracked_counts_by_anchor_class():
    rows = tracked()
    assert tuple(rows[0]) == ANCHOR_ATTENTION_FIELDS and len({r["frame_id"] for r in rows}) == 110
    got = {c: (sum(int(r["n_most_attended"]) for r in rows if r["anchor_class"] == c),
               sum(int(r["n_positions"]) for r in rows if r["anchor_class"] == c)) for c in ANCHOR_CLASSES}
    assert got == MOST_ATTENDED
    assert sum(int(r["n_positions"]) for r in rows) == 38464 and sum(int(r["n_most_attended"]) for r in rows) == 35904


def test_tracked_exceptions_are_the_centre_embedded_object_stacks():
    rows = tracked()
    departing = [r for r in rows if r["n_most_attended"] != r["n_positions"]]
    assert tuple(r["frame_id"] for r in departing) == CENTRE_EMBEDDED_OBJECT_STACKS
    assert all(r["anchor_class"] == "matrix object relativizer 2" and r["n_most_attended"] == "0" for r in departing)
    assert all(re.search(r" V N \[N \[.*\] V _\]$", r["frame"]) for r in departing)
    assert all(float(r["to_object_relativizer_1"]) > 0.8 and float(r["to_object_relativizer_2"]) < 0.2 for r in departing)
    others = [r for r in rows if r["anchor_class"] == "matrix object relativizer 2" and r not in departing]
    assert len(others) == 30 and all(re.search(r" V N \[_ V N \[.*\]\]$", r["frame"]) for r in others)  # right-branching
    assert all(float(r["to_object_relativizer_2"]) > 0.6 for r in others)
    assert {r["split"] for r in departing + others} == {"trained"}


def test_tracked_means_are_attention_shares():
    for row in tracked():
        shares = [float(row[name]) for name in ANCHOR_ATTENTION_FIELDS[-6:] if row[name]]
        assert all(0 <= share <= 1 for share in shares) and sum(shares) <= 1.0002
        assert (row[ANCHOR_ATTENTION_FIELDS[-6:][ANCHOR_CLASSES.index(row["anchor_class"])]] != "")  # the own anchor token exists


def test_tracked_page_states_the_counts():
    page = (RESULTS / "anchor_attention.md").read_text()
    assert COMMAND in page
    assert "| matrix object relativizer 2 | 60 | 5120 | 0.419 | 0.061, 0.777 | 2560 / 5120 (0.5000) | 30 | 0 | 30 |" in page
    assert "| all | 110 | 38464 | 0.887 | 0.061, 1.000 | 35904 / 38464 (0.9334) |  |  |  |" in page
    for anchor_class in ("`<bos>`", "matrix verb", "matrix subject relativizer 1", "matrix subject relativizer 2",
                         "matrix object relativizer 1"):
        row = next(line for line in page.splitlines() if line.startswith(f"| {anchor_class} | "))
        assert row.endswith("(1.0000) | " + row.split(" | ")[1] + " | 0 | 0 |")  # every frame, every position
    assert sum(bool(re.match(r"\| F\d", line)) for line in page.splitlines()) == 30


@pytest.mark.checkpoint
@pytest.mark.slow
def test_main_reproduces_the_tracked_results(checkpoint, tmp_path):
    run_anchor_attention.main(["--checkpoint", str(checkpoint), "--out", str(tmp_path)])
    with (tmp_path / "anchor_attention.csv").open(newline="") as handle:
        new = list(csv.DictReader(handle))
    old = tracked()
    assert len(new) == len(old)
    for a, b in zip(new, old):
        for name in ANCHOR_ATTENTION_FIELDS:
            if name.startswith("to_") and a[name]:
                assert abs(float(a[name]) - float(b[name])) <= 2e-4, (a["frame_id"], name)  # float32 kernels differ across machines
            else:
                assert a[name] == b[name], (a["frame_id"], name)
    blank = re.compile(r"\d\.\d{3}\b")
    assert blank.sub("#", (tmp_path / "anchor_attention.md").read_text()) == blank.sub("#", (RESULTS / "anchor_attention.md").read_text())
