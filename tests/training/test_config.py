"""Tests of training/config.py: every constant of Sec 3.2, literally."""

from __future__ import annotations

from training import config


def test_architecture_constants() -> None:
    assert config.N_LAYER == 4
    assert config.N_HEADS == (2, 4)
    assert config.PAPER_N_HEAD == 2
    assert config.D_MODEL == 256
    assert config.D_MLP == 1024
    assert config.DROPOUT == 0.0
    assert config.TIE_EMBEDDINGS is False


def test_optimisation_constants() -> None:
    assert config.LEARNING_RATE == 1e-3
    assert config.ADAM_BETAS == (0.9, 0.95)
    assert config.BATCH_SIZE == 256
    assert config.TOTAL_STEPS == 75_000
    assert config.WARMUP_STEPS == 1_000
    assert config.DECAY_START_STEP == 50_000


def test_constants_the_paper_does_not_state() -> None:
    assert config.WEIGHT_DECAY == 0.0
    assert config.GRAD_CLIP == 1.0
    assert config.EVAL_EVERY == 2_500
    assert config.CHECKPOINT_EVERY == 5_000
    assert config.EVAL_BATCH_SIZE == 1_024


def test_seeds() -> None:
    assert config.SEEDS == (42, 43, 44, 45, 46)
    assert config.PAPER_SEED == 42


def test_cadence_is_consistent() -> None:
    assert config.CHECKPOINT_EVERY % config.EVAL_EVERY == 0          # every checkpoint has an evaluation
    assert config.TOTAL_STEPS % config.CHECKPOINT_EVERY == 0
    assert config.WARMUP_STEPS < config.DECAY_START_STEP < config.TOTAL_STEPS


def test_constants_are_immutable_and_documented() -> None:
    source = open(config.__file__).read()
    for name in [n for n in vars(config) if n.isupper()]:
        assert isinstance(getattr(config, name), (int, float, bool, tuple)), name
        assert f'{name}: ' in source and f'\n{name}: ' in source, name
    assert config.__doc__.rstrip().splitlines()[0].endswith("Data only.")
