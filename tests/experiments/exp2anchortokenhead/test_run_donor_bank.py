"""Tests of ``run_donor_bank.py``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from experiments.exp2anchortokenhead import run_donor_bank
from experiments.exp2anchortokenhead.bank import DonorBank
from experiments.exp2anchortokenhead.config import ARTIFACTS, BANK_FILE

COMMAND = "uv run python experiments/exp2anchortokenhead/run_donor_bank.py"


def test_docstring_opens_with_the_command_and_its_run_time():
    lines = run_donor_bank.__doc__.splitlines()
    assert "CPU, about" in lines[0] and lines[2].strip() == COMMAND


def test_script_runs_by_path():
    path = Path(run_donor_bank.__file__)
    shown = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True, check=True).stdout
    assert COMMAND in shown and "--checkpoint" in shown and "--out" in shown


def test_default_output_is_gitignored_artifacts():
    assert ARTIFACTS.name == "artifacts" and BANK_FILE == "donor_bank.npz"


@pytest.mark.checkpoint
@pytest.mark.slow
def test_main_writes_the_bank(bank_path):
    bank = DonorBank.load(bank_path)
    assert bank_path.name == BANK_FILE and len(bank) == 38464 and sum(bank.n_donors) == 3520
