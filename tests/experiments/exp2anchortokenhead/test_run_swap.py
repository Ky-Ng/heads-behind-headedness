"""Tests of ``run_swap.py`` and of its tracked results (Sec 5, the swap experiment; Fig 8).

The reference counts are those the research code stored for seed 42 in its nine ``constituent_move/F0xx_<swap>.json``
files (complete trades = its ``exact``).
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.exp2anchortokenhead import run_swap
from experiments.exp2anchortokenhead.config import RESULTS, SWAP_CONDITIONS, SWAP_FRAMES, SWAP_OFFSETS, SWAP_SKELETONS
from experiments.exp2anchortokenhead.swap import swap_frame
from experiments.exp2anchortokenhead.tables import SWAP_FIELDS, swap_rows

COMMAND = "uv run python experiments/exp2anchortokenhead/run_swap.py"

BARE = {
    # frame: (sentences swapped, complete trades at offsets 0, 1, 10, 37, 80), bare skeleton
    "F031": (128, (1, 108, 120, 95, 124)),
    "F032": (128, (0, 9, 8, 0, 5)),
    "F033": (128, (0, 0, 0, 0, 0)),
    "F034": (128, (0, 0, 0, 0, 0)),
    "F039": (125, (3, 101, 120, 106, 120)),
    "F047": (128, (0, 0, 0, 0, 0)),
    "F049": (128, (0, 0, 0, 0, 0)),
    "F017": (128, (0, 0, 0, 0, 0)),
    "F125": (128, (0, 0, 0, 0, 0)),
}

F031_OTHER_SKELETONS = {"det": (0, 8, 17, 7, 25), "adj": (5, 84, 122, 111, 123), "adv": (35, 100, 119, 117, 125),
                        "full": (14, 11, 28, 31, 7)}

F039_SENTENCES = {"bare": 125, "det": 120, "adj": 16, "adv": 111, "full": 82}
"""Sentences of F039 (held out) that the model translates at all five offsets, of 128, per skeleton."""


def tracked() -> dict[tuple[str, str, int, str], dict[str, str]]:
    with (RESULTS / "swap.csv").open(newline="") as handle:
        return {(r["frame_id"], r["skeleton"], int(r["offset"]), r["condition"]): r for r in csv.DictReader(handle)}


def test_docstring_opens_with_the_command_and_its_run_time():
    lines = run_swap.__doc__.splitlines()
    assert "CPU, about" in lines[0] and lines[2].strip() == COMMAND


def test_script_runs_by_path():
    path = Path(run_swap.__file__)
    shown = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True, check=True).stdout
    assert COMMAND in shown and "--checkpoint" in shown and "--out" in shown


def test_tracked_csv_covers_every_cell():
    rows = tracked()
    assert len(rows) == 9 * 5 * 5 * 3 == 675
    assert set(rows) == {(f, s, o, c) for f in SWAP_FRAMES for s in SWAP_SKELETONS for o in SWAP_OFFSETS for c in SWAP_CONDITIONS}
    assert tuple(next(iter(rows.values()))) == SWAP_FIELDS
    assert all(r["n_drawn"] == "128" for r in rows.values())


def test_complete_trades_on_the_bare_skeleton():
    rows = tracked()
    got = {f: (int(rows[f, "bare", 0, "swap"]["n"]), tuple(int(rows[f, "bare", o, "swap"]["complete_trades"]) for o in SWAP_OFFSETS))
           for f in SWAP_FRAMES}
    assert got == BARE


def test_complete_trades_of_f031_on_the_other_skeletons():
    rows = tracked()
    got = {s: tuple(int(rows["F031", s, o, "swap"]["complete_trades"]) for o in SWAP_OFFSETS) for s in F031_OTHER_SKELETONS}
    assert got == F031_OTHER_SKELETONS


def test_sentences_kept():
    rows = tracked()
    assert {s: int(rows["F039", s, 0, "swap"]["n"]) for s in SWAP_SKELETONS} == F039_SENTENCES
    assert all(r["n"] == "128" for key, r in rows.items() if key[0] != "F039")


def test_controls():
    """Research code's write-up: same class 27870 / 27870 unchanged; random direction, 3 complete trades in total."""
    rows = tracked()
    same_class = [r for key, r in rows.items() if key[3] == "same class"]
    assert sum(int(r["n"]) for r in same_class) == sum(int(r["unchanged"]) for r in same_class) == 27870
    assert sum(int(r["complete_trades"]) for r in same_class) == 0
    assert sum(int(r["complete_trades"]) for key, r in rows.items() if key[3] == "random") == 3


def test_only_two_frames_reach_complete_trades_in_most_sentences():
    rows = tracked()
    best = {f: max(int(rows[f, s, o, "swap"]["complete_trades"]) / int(rows[f, s, o, "swap"]["n"]) for s in SWAP_SKELETONS
                   for o in SWAP_OFFSETS) for f in SWAP_FRAMES}
    assert {f for f, share in best.items() if share > 0.5} == {"F031", "F039"}
    assert all(share < 0.1 for f, share in best.items() if f not in ("F031", "F039"))


def test_verbs_are_traded_where_nouns_are_not():
    """Sec 5: "partial swaps [...] but the nouns may not swap positions": F032, bare skeleton, summed over the offsets."""
    rows = tracked()
    verbs = sum(int(rows["F032", "bare", o, "swap"]["verb_traded"]) for o in SWAP_OFFSETS) / sum(
        int(rows["F032", "bare", o, "swap"]["verb_slots"]) for o in SWAP_OFFSETS)
    nouns = sum(int(rows["F032", "bare", o, "swap"]["noun_traded"]) for o in SWAP_OFFSETS) / sum(
        int(rows["F032", "bare", o, "swap"]["noun_slots"]) for o in SWAP_OFFSETS)
    assert verbs > 0.9 and nouns < 0.6


def test_tracked_page():
    page = (RESULTS / "swap.md").read_text()
    assert "| F031 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 128 of 128 | 1 | 108 | 120 | 95 | 124 |" in page
    assert "| F039 | (2,0) | held out | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 125 of 128 | 3 | 101 | 120 | 106 | 120 |" in page
    assert "| same class | 225 | 27870 | 27870 | 0 |" in page
    assert COMMAND in page


def test_fig8_example():
    lines = (RESULTS / "fig8_example.md").read_text().splitlines()
    assert "| Head-initial input | cat which drags snake who observes fox vanishes |  |" in lines
    assert "| Original translation | fox observes who snake drags which cat vanishes |  |" in lines
    assert "| Traded target | snake drags who fox observes which cat vanishes |  |" in lines
    assert "| Output under the swap, position offset 0 | snake drags who snake observes which cat vanishes | no |" in lines
    for offset in (1, 10):
        assert f"| Output under the swap, position offset {offset} | snake drags who fox observes which cat vanishes | yes |" in lines
    assert sum(line.startswith("| Output under the swap, position offset") for line in lines) == 5


@pytest.mark.checkpoint
@pytest.mark.slow
def test_swap_frame_reproduces_the_tracked_rows_of_f031_bare(bridge):
    rows = tracked()
    for row in swap_rows(list(swap_frame(bridge, "F031", skeletons=("bare",)))):
        assert {k: str(v) for k, v in row.items()} == rows["F031", "bare", row["offset"], row["condition"]]
