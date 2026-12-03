"""The training loop of paper Sec 3.2: one run is a training mixture, an architecture and a seed.

A run does, in this order, what the research code did for the runs of the paper:

1. seed torch with the run seed and construct the model (``model.build_model``);
2. AdamW and the three-phase schedule (``optim.py``);
3. for step 1, 2, ...: draw the batch of the step from the online stream (``batches.py``), compute the loss on
   the head-initial and head-final words (``objective.py``), back-propagate, clip the gradient norm to
   ``GRAD_CLIP``, update, advance the schedule (:func:`training_step`);
4. every ``EVAL_EVERY`` steps and after the last step: teacher-forced exact match on the frozen evaluation
   sets at the offsets 0, 50 and 99 (``evaluation.py``), appended to ``metrics.csv``;
5. every ``CHECKPOINT_EVERY`` steps, at ``DECAY_START_STEP`` and after the last step: a checkpoint.

Files of a run, under ``<out>/<mixture name>/<architecture>-s<seed>/``::

    run_config.json               what was run: mixture, architecture, seed, every constant, library versions
    metrics.csv                   step, subset, frame_id, offset, n, exact_match, token_accuracy; one block per evaluation
    checkpoints/step<NNNNNN>/     config.json, generation_config.json, model.safetensors, tokenizer.json, tokenizer_config.json

The paper's model is the run (paper's mixture, ``gpt2-4l2h256d``, seed 42), checkpoint ``step075000``.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import torch
import transformers
from jaxtyping import Int
from torch import Tensor
from transformers import GPT2LMHeadModel

from grammar.constructions import PAPER_MIXTURE, Construction, mixture_name, stream_weights
from grammar.datasets import EVAL_OFFSETS, MAX_SEQUENCE_LENGTH, N_POSITIONS, SEED, train_max_offset
from training.batches import batch_loader
from training.config import (
    ADAM_BETAS, BATCH_SIZE, CHECKPOINT_EVERY, DECAY_START_STEP, DROPOUT, EVAL_EVERY, GRAD_CLIP, LEARNING_RATE,
    PAPER_SEED, TIE_EMBEDDINGS, TOTAL_STEPS, WARMUP_STEPS, WEIGHT_DECAY,
)
from training.evaluation import (
    RESULT_COLUMNS, encode_evaluation_sets, evaluate, exact_match, mean_over_offsets, result_rows, write_rows,
)
from training.model import PAPER_ARCHITECTURE, Architecture, build_model, save_checkpoint
from training.objective import training_loss, word_masks
from training.optim import build_optimizer, build_scheduler

METRICS_COLUMNS: tuple[str, ...] = ("step", *RESULT_COLUMNS)
"""Columns of a run's ``metrics.csv``: the optimiser step of the evaluation, then ``evaluation.RESULT_COLUMNS``
(evaluation set, frame, offset, number of sentences, exact match, token accuracy)."""

DEFAULT_OUT: Path = Path(__file__).resolve().parents[2] / "artifacts" / "training"
"""Folder that receives one sub-folder per training mixture: ``<repository>/artifacts/training`` (not tracked by git)."""

WANDB_PROJECT: str = "heads-behind-headedness"
"""Prefix of the Weights & Biases project of a run; the mixture name is appended, so the runs of one training
mixture share a project. Used only when logging is asked for."""


def run_name(architecture: Architecture = PAPER_ARCHITECTURE, seed: int = PAPER_SEED) -> str:
    """Folder name of a run inside its mixture's folder: ``<architecture>-s<seed>``.

    Parameters
    ----------
    architecture : Architecture
    seed : int

    Returns
    -------
    str

    Examples
    --------
    >>> run_name()
    'gpt2-4l2h256d-s42'
    """
    return f"{architecture.name}-s{seed}"


def run_config(mixture: frozenset[Construction], architecture: Architecture, seed: int, steps: int, device: str) -> dict[str, object]:
    """The record of a run written to ``run_config.json``: what was trained, with which constants and libraries.

    Parameters
    ----------
    mixture : frozenset[Construction]
    architecture : Architecture
    seed : int
    steps : int
        Optimiser steps of this run; fewer than ``total_steps`` for a shortened run.
    device : str

    Returns
    -------
    dict[str, object]
        JSON-serialisable.

    Examples
    --------
    >>> record = run_config(PAPER_MIXTURE, PAPER_ARCHITECTURE, 42, 75_000, "cuda")
    >>> record["mixture"], record["constructions"], record["run"]
    ('00_02_12_21_22', [[0, 0], [0, 2], [1, 2], [2, 1], [2, 2]], 'gpt2-4l2h256d-s42')
    >>> record["stream_weights"]["intransitive"], record["train_max_offset"], record["n_positions"]
    (0.1, 123, 189)
    """
    return {
        "run": run_name(architecture, seed),
        "mixture": mixture_name(mixture),
        "constructions": [list(construction) for construction in sorted(mixture)],
        "stream_weights": stream_weights(mixture),
        "architecture": architecture.name,
        "n_layer": architecture.n_layer,
        "n_head": architecture.n_head,
        "d_model": architecture.d_model,
        "d_mlp": architecture.d_mlp,
        "dropout": DROPOUT,
        "tie_embeddings": TIE_EMBEDDINGS,
        "n_positions": N_POSITIONS,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "seed": seed,
        "data_seed": SEED,
        "steps": steps,
        "total_steps": TOTAL_STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "adam_betas": list(ADAM_BETAS),
        "weight_decay": WEIGHT_DECAY,
        "grad_clip": GRAD_CLIP,
        "warmup_steps": WARMUP_STEPS,
        "decay_start_step": DECAY_START_STEP,
        "train_max_offset": train_max_offset(mixture),
        "eval_every": EVAL_EVERY,
        "eval_offsets": list(EVAL_OFFSETS),
        "checkpoint_every": CHECKPOINT_EVERY,
        "device": device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


def progress_line(step: int, log: Mapping[str, float]) -> str:
    """One console line per evaluation: time, learning rate, training losses, exact match of ``dev`` and the report halves.

    Parameters
    ----------
    step : int
    log : Mapping[str, float]
        The values of one evaluation (the keys :func:`train` logs).

    Returns
    -------
    str

    Examples
    --------
    >>> progress_line(2500, {"time/seconds": 170.2, "train/lr": 1e-3, "train/loss": 1.71, "train/loss_head_initial": 3.4,
    ...                      "train/loss_head_final": 0.02, "eval/dev/exact_match": 0.99,
    ...                      "eval/subj1_obj0_select/exact_match": 0.5, "eval/subj1_obj0_report/exact_match": 0.52})
    'step    2500  t=    170s  lr=1.00e-03  loss=1.7100  loss_head_initial=3.4000  loss_head_final=0.0200  |  dev=0.990  subj1_obj0=0.520'
    """
    losses = "  ".join(f"{key.split('/')[1]}={value:.4f}" for key, value in log.items() if key.startswith("train/loss"))
    accuracies = "  ".join(
        f"{key.split('/')[1].removesuffix('_report')}={value:.3f}" for key, value in log.items()
        if key.endswith("/exact_match") and (key.startswith("eval/dev/") or "_report/" in key)
    )
    return f"step {step:>7d}  t={log['time/seconds']:>7.0f}s  lr={log['train/lr']:.2e}  {losses}  |  {accuracies}"


def training_step(
    model: GPT2LMHeadModel, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler,
    ids: Int[Tensor, "batch sequence"], offsets: Int[Tensor, "batch"],
) -> dict[str, float]:
    """One optimiser step on one batch: loss, back-propagation, gradient clipping, update, schedule.

    Parameters
    ----------
    model : GPT2LMHeadModel
        In training mode; updated in place.
    optimizer : torch.optim.Optimizer
    scheduler : torch.optim.lr_scheduler.LRScheduler
        Advanced by one step after the update.
    ids : Int[Tensor, "batch sequence"]
    offsets : Int[Tensor, "batch"]
        The batch (``batches.Batch``), on the model's device.

    Returns
    -------
    dict[str, float]
        ``loss``: the loss that was minimised (mean over the head-initial and head-final words of the batch);
        ``loss_head_initial`` and ``loss_head_final``: the means over the words of each side alone. All three
        are values before the update.

    Examples
    --------
    >>> from training.batches import training_batch
    >>> model = build_model(Architecture(1, 1, 8, 16), seed=0).train()
    >>> optimizer = build_optimizer(model)
    >>> batch = training_batch(1, batch_size=8)
    >>> losses = training_step(model, optimizer, build_scheduler(optimizer), batch.ids, batch.offsets)
    >>> sorted(losses), 5.5 < losses["loss"] < 5.7          # about log(271) at initialisation
    (['loss', 'loss_head_final', 'loss_head_initial'], True)
    """
    loss, per_token = training_loss(model, ids, offsets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    scheduler.step()
    with torch.no_grad():
        head_initial, head_final = (mask[:, 1:] for mask in word_masks(ids))
        return {"loss": loss.item(), "loss_head_initial": per_token[head_initial].mean().item(),
                "loss_head_final": per_token[head_final].mean().item()}


def train(
    mixture: frozenset[Construction] = PAPER_MIXTURE,
    architecture: Architecture = PAPER_ARCHITECTURE,
    seed: int = PAPER_SEED,
    out_dir: Path = DEFAULT_OUT,
    steps: int = TOTAL_STEPS,
    device: str | None = None,
    workers: int = 4,
    use_wandb: bool = False,
) -> Path:
    """Train one run and write its checkpoints, ``metrics.csv`` and ``run_config.json``.

    Parameters
    ----------
    mixture : frozenset[Construction]
        Training mixture; default the paper's.
    architecture : Architecture
        Default the paper's (4 layers, 2 heads).
    seed : int
        Run seed: the initial weights.
    out_dir : Path
        The run writes into ``out_dir / <mixture name> / <architecture>-s<seed>``; an existing ``metrics.csv``
        there is replaced.
    steps : int
        Optimiser steps. A value below ``TOTAL_STEPS`` stops the same run early: batches and learning rates of
        the steps taken are those of the full run. The last step taken is evaluated and saved.
    device : str or None
        ``"cuda"``, ``"cpu"``, ...; ``None`` takes the GPU when there is one.
    workers : int
        Loader processes generating batches ahead of the optimiser (speed only).
    use_wandb : bool
        Log every evaluation to Weights & Biases. The package is imported only when this is set.

    Returns
    -------
    Path
        The run folder.

    Raises
    ------
    ValueError
        If ``steps`` is not between 1 and ``TOTAL_STEPS``: the schedule ends there.

    Examples
    --------
    >>> train(steps=75_001)
    Traceback (most recent call last):
    ValueError: steps must be between 1 and 75000, the end of the learning-rate schedule; got 75001
    >>> run_dir = train()  # doctest: +SKIP
    >>> sorted(path.name for path in run_dir.iterdir())  # doctest: +SKIP
    ['checkpoints', 'metrics.csv', 'run_config.json']
    """
    if not 1 <= steps <= TOTAL_STEPS:
        raise ValueError(f"steps must be between 1 and {TOTAL_STEPS}, the end of the learning-rate schedule; got {steps}")
    device = torch.device(device if device is not None else "cuda" if torch.cuda.is_available() else "cpu")
    run_dir = out_dir / mixture_name(mixture) / run_name(architecture, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = run_config(mixture, architecture, seed, steps, str(device))
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    evaluation = encode_evaluation_sets(mixture)

    model = build_model(architecture, seed).to(device)
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)

    logger = None
    if use_wandb:
        import wandb

        logger = wandb.init(project=f"{WANDB_PROJECT}-{config['mixture']}", group=architecture.name,
                            job_type=f"seed{seed}", name=config["run"], config=config, dir=str(run_dir))

    window: dict[str, float] = defaultdict(float)
    window_steps = 0
    evaluated = False
    start = time.time()
    model.train()
    for batch in batch_loader(steps, mixture, workers):
        step = batch.step
        for key, value in training_step(model, optimizer, scheduler, batch.ids.to(device), batch.offsets.to(device)).items():
            window[f"train/{key}"] += value
        window_steps += 1

        last = step == steps
        if step % EVAL_EVERY == 0 or last:
            log = {"time/seconds": time.time() - start, "train/lr": scheduler.get_last_lr()[0]}
            log.update({key: value / window_steps for key, value in window.items()})
            window.clear()
            window_steps = 0
            rows = result_rows(evaluation, *evaluate(model, evaluation.ids))
            for subset, by_offset in exact_match(rows).items():
                log[f"eval/{subset}/exact_match"] = mean_over_offsets(by_offset)
                log.update({f"eval/{subset}/exact_match@{offset}": value for offset, value in by_offset.items()})
            write_rows(run_dir / "metrics.csv", [{"step": step, **row} for row in rows], METRICS_COLUMNS, append=evaluated)
            evaluated = True
            if logger is not None:
                logger.log(log, step=step)
            print(progress_line(step, log), flush=True)

        if step % CHECKPOINT_EVERY == 0 or last or step == DECAY_START_STEP:
            save_checkpoint(model, run_dir / "checkpoints" / f"step{step:06d}")

    if logger is not None:
        logger.finish()
    return run_dir
