"""Constants of Experiment 6. Everything not listed here is the paper's recipe (``training.config``)."""

from __future__ import annotations

from pathlib import Path

from training.config import DECAY_START_STEP, TOTAL_STEPS

REPOSITORY: Path = Path(__file__).resolve().parents[2]
"""Root of the repository."""

DEFAULT_OUT: Path = REPOSITORY / "artifacts" / "exp6"
"""Runs, logs and the batch cache (not tracked by git)."""

SHARED: str = "shared"
"""The paper's vocabulary: one token per word, used on both sides."""
DISJOINT: str = "disjoint"
"""Experiment 6's vocabulary: every word has one token before ``<sep>`` and another after it."""
VOCABULARY_NAMES: tuple[str, ...] = (SHARED, DISJOINT)

DECAY: str = "decay"
"""The paper's schedule: the learning rate falls to zero from step 50,000 to 75,000."""
CONSTANT: str = "constant"
"""The control: the ``decay`` run of the same seed, continued from step 50,000 at the peak rate."""
SCHEDULES: tuple[str, ...] = (DECAY, CONSTANT)

PILOT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
MAIN_SEEDS: tuple[int, ...] = (47, 48, 49, 50, 51, 52, 53, 54, 55, 56)

EVALUATION_STEPS: tuple[int, ...] = (0, 100, 250, 500, 750, 1_000, 1_500, 2_000, *range(2_500, TOTAL_STEPS + 1, 2_500))
"""Steps that are evaluated and saved: dense while the trained constructions are being learned, then every 2,500."""

BRANCH_STEP: int = DECAY_START_STEP
"""Step whose full state (weights and optimiser) a ``decay`` run keeps, for its ``constant`` continuation."""

TRAIN_LENGTH: int = 66
"""Longest training sequence of the paper's mixture, in tokens (``grammar.datasets``). Batches are padded to this and
not to 90: padding is masked from attention and loss, so only the compute changes."""

GATE_TRAINED: float = 0.98
"""Pilot gate: lowest exact match on trained constructions (``dev``) allowed for any pilot seed."""
GATE_HELD_OUT: float = 0.90
"""Pilot gate: at least one pilot seed must reach this mean over the held-out constructions."""
HELD_OUT_SETS: tuple[str, ...] = ("subj0_obj1_report", "subj1_obj0_report", "subj1_obj1_report", "subj2_obj0_report")
"""The held-out transitive constructions (0,1), (1,0), (1,1) and (2,0), ``_report`` halves as in the paper."""
