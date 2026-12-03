"""Shared fixtures of the grammar tests.

Reference digests in these tests were computed once from the research repository (the files it
generated on 2026-11-08 and values printed by its own code); the comment next to each digest says
how. The tests themselves read nothing outside this repository.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from grammar.constructions import PAPER_MIXTURE, mixture_name
from grammar.run_generate import main

REPOSITORY = Path(__file__).resolve().parents[2]
CHECKPOINT = REPOSITORY / "artifacts" / "checkpoints" / "gpt2-4l2h256d-s42" / "step075000"


@pytest.fixture(scope="session")
def sha256_json() -> Callable[[object], str]:
    """sha256 of the canonical JSON of an object: sorted keys, separators ``,`` and ``:``, tuples as lists."""
    def digest(obj: object) -> str:
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return digest


@pytest.fixture(scope="session")
def sha256_file() -> Callable[[Path], str]:
    """sha256 of the bytes of a file."""
    return lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def paper_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Folder with the dataset of the paper's training mixture, written once per session by the command line."""
    out = tmp_path_factory.mktemp("dataset")
    main(["--out", str(out)])
    return out / mixture_name(PAPER_MIXTURE)


@pytest.fixture(scope="session")
def checkpoint_dir() -> Path:
    """Folder of the trained seed-42 checkpoint; the test is skipped when it is not on disk."""
    if not (CHECKPOINT / "tokenizer.json").is_file():
        pytest.skip(f"checkpoint not found at {CHECKPOINT.relative_to(REPOSITORY)}")
    return CHECKPOINT
