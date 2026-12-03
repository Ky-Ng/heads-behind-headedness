"""Tests of grammar/run_generate.py: the command line writes the documented layout."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from grammar import run_generate
from grammar.run_generate import DEFAULT_OUT, main, n_rows


def test_default_output_folder_is_inside_artifacts() -> None:
    repository = Path(__file__).resolve().parents[2]
    assert DEFAULT_OUT == repository / "artifacts" / "dataset"


def test_layout(paper_dataset: Path) -> None:
    assert paper_dataset.name == "00_02_12_21_22"
    assert sorted(p.name for p in paper_dataset.iterdir()) == ["filled", "frames.csv"]
    held_out = ("subj1_obj1", "subj0_obj1", "subj1_obj0", "subj2_obj0", "intransitive_subj1",
                "rc_rc_rc_matrix_subject", "rc_rc_rc_matrix_object", "rc_rc_rc_matrix_both")
    assert sorted(p.stem for p in (paper_dataset / "filled").iterdir()) == sorted(
        ["dev", "train_sample", *(f"{split}_{half}" for split in held_out for half in ("select", "report"))])
    assert n_rows(paper_dataset / "frames.csv") == 506
    assert n_rows(paper_dataset / "filled" / "dev.csv") == 2_064
    assert n_rows(paper_dataset / "filled" / "train_sample.csv") == 25_600


def test_unknown_mixture_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--mixture", "00_11", "--out", str(tmp_path)])           # a mixture, but not one of the sweep
    assert not list(tmp_path.iterdir())


def test_documented_command_runs_as_a_script() -> None:
    """The docstring opens with ``uv run python src/grammar/run_generate.py``: run that file as a script (``--help``
    only, nothing is generated). Run this way, Python puts ``src/grammar`` first on the import path."""
    repository = Path(__file__).resolve().parents[2]
    command = "uv run python src/grammar/run_generate.py"
    assert run_generate.__doc__.splitlines()[2].strip().startswith(command)
    done = subprocess.run([sys.executable, "-B", "src/grammar/run_generate.py", "--help"], cwd=repository,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert command in done.stdout and "--mixture" in done.stdout
