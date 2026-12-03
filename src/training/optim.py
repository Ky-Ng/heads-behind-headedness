"""The optimiser and learning-rate schedule of paper Sec 3.2.

"AdamW optimizer (eta = 1e-3, beta = (0.9, 0.95)) [...] there is a 1k step linear warmup followed by a linear
decay to zero after 50k steps." As run, the schedule has three phases: a linear warm-up over the first 1,000
steps, the peak rate up to step 50,000, and a linear decay that reaches zero at step 75,000. Weight decay is 0
and the gradient is clipped to norm 1 (``config.GRAD_CLIP``, applied in ``train.py``); the paper states neither.
"""

from __future__ import annotations

import torch
from torch import nn

from training.config import ADAM_BETAS, DECAY_START_STEP, LEARNING_RATE, TOTAL_STEPS, WARMUP_STEPS, WEIGHT_DECAY


def learning_rate(step: int) -> float:
    """The learning rate after ``step`` optimiser steps, i.e. the rate of update number ``step + 1``.

    Parameters
    ----------
    step : int
        Optimiser steps already taken; 0 before the first update.

    Returns
    -------
    float
        ``1e-3 * (step + 1) / 1000`` during the warm-up, ``1e-3`` up to step 50,000, then
        ``1e-3 * (75000 - step) / 25000``.

    Examples
    --------
    >>> [learning_rate(step) for step in (0, 1, 500, 999, 1000, 49_999, 50_000)]
    [1e-06, 2e-06, 0.000501, 0.001, 0.001, 0.001, 0.001]
    >>> [learning_rate(step) for step in (50_001, 62_500, 74_999, 75_000)]
    [0.00099996, 0.0005, 4e-08, 0.0]
    """
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    if step < DECAY_START_STEP:
        return LEARNING_RATE
    return LEARNING_RATE * (TOTAL_STEPS - step) / (TOTAL_STEPS - DECAY_START_STEP)


def build_optimizer(model: nn.Module) -> torch.optim.AdamW:
    """AdamW over every parameter of the model, in one parameter group.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    torch.optim.AdamW
        Learning rate 1e-3, betas (0.9, 0.95), weight decay 0, epsilon at the torch default (1e-8).

    Examples
    --------
    >>> optimizer = build_optimizer(nn.Linear(4, 2))
    >>> group = optimizer.param_groups[0]
    >>> len(optimizer.param_groups), group["lr"], group["betas"], group["weight_decay"], group["eps"]
    (1, 0.001, (0.9, 0.95), 0.0, 1e-08)
    """
    return torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, betas=ADAM_BETAS)


def build_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LambdaLR:
    """The scheduler that sets the optimiser's rate to :func:`learning_rate` step by step.

    It is stepped once after every optimiser step, so update number ``k`` (counted from 1) uses
    ``learning_rate(k - 1)``: the first update uses 1e-6 and the last update of a 75,000-step run 4e-8; the
    rate 0 is reached only after the last update.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer

    Returns
    -------
    torch.optim.lr_scheduler.LambdaLR

    Examples
    --------
    >>> optimizer = build_optimizer(nn.Linear(4, 2))
    >>> scheduler = build_scheduler(optimizer)
    >>> rates = [scheduler.get_last_lr()[0]]
    >>> for _ in range(3):
    ...     optimizer.step()
    ...     scheduler.step()
    ...     rates.append(scheduler.get_last_lr()[0])
    >>> rates == [learning_rate(0), learning_rate(1), learning_rate(2), learning_rate(3)]
    True
    """
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(step) / LEARNING_RATE)
