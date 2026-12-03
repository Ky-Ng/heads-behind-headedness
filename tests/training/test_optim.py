"""Tests of training/optim.py: AdamW as in Sec 3.2 and the warm-up, plateau, linear-decay schedule."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from training.config import TOTAL_STEPS
from training.model import Architecture, build_model
from training.optim import build_optimizer, build_scheduler, learning_rate

# `TrainConfig.lr_at(step)` of the research code's recipe for the paper's runs, printed by that code. The scheduler
# of the research code returned the same values after `step` scheduler steps.
RESEARCH_RATES = {
    0: 1e-06, 1: 2e-06, 500: 0.000501, 999: 0.001, 1000: 0.001, 1001: 0.001, 49_999: 0.001, 50_000: 0.001,
    50_001: 0.00099996, 62_500: 0.0005, 74_999: 4e-08, 75_000: 0.0,
}


def test_learning_rate_equals_the_research_code() -> None:
    assert {step: learning_rate(step) for step in RESEARCH_RATES} == RESEARCH_RATES


def test_schedule_has_three_phases() -> None:
    warmup = [learning_rate(step) for step in range(1_000)]
    assert warmup == sorted(warmup) and warmup[0] == 1e-6 and warmup[-1] == 1e-3          # linear warm-up, never 0
    assert {learning_rate(step) for step in range(1_000, 50_001, 500)} == {1e-3}          # plateau
    decay = [learning_rate(step) for step in range(50_000, 75_001, 2_500)]
    assert decay == sorted(decay, reverse=True) and decay[-1] == 0.0
    assert decay[5] == pytest.approx(1e-3 * 0.5)                                         # linear: half-way at 62,500


def test_scheduler_follows_learning_rate() -> None:
    optimizer = build_optimizer(nn.Linear(2, 2))
    scheduler = build_scheduler(optimizer)
    multiplier = scheduler.lr_lambdas[0]
    assert {step: 1e-3 * multiplier(step) for step in RESEARCH_RATES} == RESEARCH_RATES
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(1_002):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    # the rate in force for update k (counted from 1) is learning_rate(k - 1)
    assert rates[0] == 1e-6 and rates[1] == 2e-6 and rates[500] == 0.000501
    assert rates[999] == rates[1_000] == rates[1_001] == 1e-3


def test_last_update_of_a_full_run_has_a_positive_rate() -> None:
    assert learning_rate(TOTAL_STEPS - 1) == 4e-08 and learning_rate(TOTAL_STEPS) == 0.0


def test_optimizer_is_adamw_over_every_parameter_without_weight_decay(tiny: Architecture) -> None:
    model = build_model(tiny, seed=0)
    optimizer = build_optimizer(model)
    assert type(optimizer) is torch.optim.AdamW
    assert len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert (group["lr"], group["betas"], group["weight_decay"], group["eps"], group["amsgrad"]) == (1e-3, (0.9, 0.95), 0.0, 1e-8, False)
    assert len(group["params"]) == len(list(model.parameters()))          # layer norms and biases included
