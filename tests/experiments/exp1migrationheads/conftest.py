"""Shared fixtures of the tests of Experiment 1 (``experiments/exp1migrationheads``).

Tests of the logic run on hand-made input. Tests marked ``checkpoint`` recompute a paper item with the trained
model and are skipped when it is not on disk; those that patch the twelve frames of Table 2 are also marked ``slow``.

Reference numbers come from two places, named in the comment next to each: the paper's text, and the research
repository (its stored results for seed 42, its generated table, its figure files). The tests read nothing outside
this repository.
"""

from __future__ import annotations

import doctest
import hashlib
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from experiments.exp1migrationheads import depth_budget, fig4, fig6, table2
from experiments.exp1migrationheads.config import FIG4_PANELS
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.metrics import HeadPosition
from residualpatching.model import LOCAL_CHECKPOINT, load_bridge
from residualpatching.patch import ResidualPatchResult, pair_fields
from residualpatching.sites import residual_sites

REPOSITORY = Path(__file__).resolve().parents[3]
NUMBER = re.compile(r"-?\d+\.\d+")


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    """Folder of the paper's checkpoint; the test is skipped when it is not on disk."""
    if not (LOCAL_CHECKPOINT / "model.safetensors").is_file():
        pytest.skip(f"checkpoint not found at {LOCAL_CHECKPOINT}")
    return LOCAL_CHECKPOINT


@pytest.fixture(scope="session")
def bridge(checkpoint: Path):
    """The paper's model as a bridge."""
    return load_bridge(checkpoint)


@pytest.fixture(scope="session")
def fig4_results(bridge) -> dict[str, ResidualPatchResult]:
    """The residual-stream grids of the two frames of Fig 4, as the runner computes them."""
    return {frame_id: fig4.patch_frame(bridge, frame_id) for frame_id in dict.fromkeys(panel.frame_id for panel in FIG4_PANELS)}


@pytest.fixture(scope="session")
def fig6_rows(bridge) -> dict[int, list[HeadPosition]]:
    """The rows of Fig 6, as the runner computes them."""
    return fig6.patch_frame(bridge)


@pytest.fixture(scope="session")
def table2_positions(bridge) -> dict[int, list[tuple[str, HeadPosition]]]:
    """The per-position rows of Table 2 (twelve frames), as the runner computes them. About 3 minutes."""
    return table2.patch_frames(bridge)


@pytest.fixture(scope="session")
def depth_budget_rows(bridge) -> list[depth_budget.DepthBudgetRow]:
    """The rows of the depth-budget summary (twelve frames), as the runner computes them. About 3 minutes."""
    return depth_budget.patch_frames(bridge)


@pytest.fixture(scope="session")
def synthetic_grid() -> Callable[..., ResidualPatchResult]:
    """Build a residual-stream grid of a real frame whose LogitDif is chosen by the caller.

    ``make(frame_id, logit_dif)`` takes ``logit_dif`` of shape ``[pair, site, position, prediction]`` and returns a
    result over the real pairs of the frame (skeleton ``det``, five sites) whose patched logits are
    ``original + logit_dif * (counterfactual - original)``, so that ``metrics.logit_dif`` gives the array back.
    The unpatched runs put logit 4 on the right next token, so every sentence counts as translated.
    """
    def make(frame_id: str, values: np.ndarray) -> ResidualPatchResult:
        stimuli = pair_fields(pairs_for_frame(frame_id, "det", len(values)))
        ids = {"original": stimuli["ids_original"], "counterfactual": stimuli["ids_counterfactual"]}
        n_pairs, seq_len = ids["original"].shape
        runs = {}
        for name, tokens in ids.items():
            runs[name] = np.zeros((n_pairs, seq_len, 271), np.float32)
            for position in range(seq_len - 1):
                runs[name][np.arange(n_pairs), position, tokens[:, position + 1]] = 4.0
        predictions = list(stimuli["prediction_positions"])
        start, end = runs["original"][:, predictions], runs["counterfactual"][:, predictions]  # [pair, prediction, vocab]
        logits = start[:, None, None] + values[..., None].astype(np.float32) * (end - start)[:, None, None]
        for k, position in enumerate(predictions):
            logits[:, :, position + 1:, k] = np.nan
        return ResidualPatchResult(**stimuli, original_logits=runs["original"], counterfactual_logits=runs["counterfactual"],
                                   logits=logits, sites=residual_sites(4))
    return make


@pytest.fixture(scope="session")
def same_up_to_numbers() -> Callable[[str, str, float], bool]:
    """Compare two texts: equal outside their decimal numbers, and the numbers equal within a tolerance.

    Stored result files are compared with recomputed ones this way, because a forward pass on other hardware
    changes LogitDif in the seventh decimal, which can change the last printed digit of a number.
    """
    def same(first: str, second: str, tolerance: float) -> bool:
        if NUMBER.sub("#", first) != NUMBER.sub("#", second):
            return False
        return bool(np.allclose([float(x) for x in NUMBER.findall(first)], [float(x) for x in NUMBER.findall(second)],
                                rtol=0, atol=tolerance))
    return same


@pytest.fixture(scope="session")
def pixel_digest() -> Callable[[Path], tuple[tuple[int, ...], str]]:
    """Shape and sha256 of the RGBA pixels of a PNG file."""
    def digest(path: Path) -> tuple[tuple[int, ...], str]:
        pixels = np.asarray(Image.open(path).convert("RGBA"))
        return pixels.shape, hashlib.sha256(pixels.tobytes()).hexdigest()
    return digest


@pytest.fixture(scope="session")
def differing_pixels() -> Callable[[Path, Path], int]:
    """Number of pixels in which two PNG files of the same size differ; -1 when their sizes differ."""
    def count(first: Path, second: Path) -> int:
        a, b = (np.asarray(Image.open(path).convert("RGBA")) for path in (first, second))
        return int((a != b).any(-1).sum()) if a.shape == b.shape else -1
    return count


@pytest.fixture(scope="session")
def run_script() -> Callable[..., subprocess.CompletedProcess]:
    """Run a runner of the experiment by path from the repository root, as its docstring says."""
    def run(name: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", f"experiments/exp1migrationheads/{name}", *args], cwd=REPOSITORY,
                              capture_output=True, text=True, timeout=600)
    return run


@pytest.fixture(scope="session")
def run_skipped_examples(bridge) -> Callable[[ModuleType], tuple[int, int]]:
    """Run the docstring examples of a module that are marked ``+SKIP`` because they need the checkpoint.

    Returns ``(failed, attempted)`` over the examples of every docstring that has at least one skipped example.
    """
    def run(module: ModuleType) -> tuple[int, int]:
        runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
        for test in doctest.DocTestFinder().find(module, module.__name__):
            if not any(example.options.get(doctest.SKIP) for example in test.examples):
                continue
            for example in test.examples:
                example.options.pop(doctest.SKIP, None)
            runner.run(test)
        return runner.failures, runner.tries
    return run
