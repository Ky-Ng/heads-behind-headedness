"""One training run of Experiment 6: a vocabulary, a seed and a learning-rate schedule.

The recipe is the paper's (``training.train``) and uses its functions for the initial weights, optimiser, schedule, loss
masks and evaluation. What differs: the vocabulary, the steps that are evaluated and saved, batches read from
``batchcache``, and, for ``schedule="constant"``, a start from the state that the ``decay`` run of the same seed kept at
step 50,000.

Files of a run, under ``<out>/runs/<vocabulary>/<architecture>-s<seed>[-constant]/``::

    run_config.json            what was run
    metrics.csv                one block of rows per evaluation, the columns of ``training.train``
    losses.csv                 mean training losses since the previous evaluation
    checkpoints/step<NNNNNN>/  a Hugging Face model folder; the tokenizer has the run's vocabulary
    state_step050000.pt        ``decay`` runs only: weights, optimiser and schedule at the branch step
    resume.pt                  while unfinished: the state of the last evaluated step
    DONE                       the last step; written last
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import transformers
from jaxtyping import Int
from tokenizers import Tokenizer, models, pre_tokenizers
from torch import Tensor
from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast

from experiments.exp6 import batchcache
from experiments.exp6.config import BRANCH_STEP, CONSTANT, DECAY, EVALUATION_STEPS, SCHEDULES, TRAIN_LENGTH
from experiments.exp6.vocabulary import convert, vocabulary
from grammar.constructions import PAPER_MIXTURE
from grammar.datasets import N_POSITIONS
from grammar.vocab import BOS, PAD, SEP
from training.config import GRAD_CLIP, LEARNING_RATE, TOTAL_STEPS
from training.evaluation import EvaluationData, encode_evaluation_sets, evaluate, exact_match, mean_over_offsets, read_rows, result_rows, write_rows
from training.model import PAPER_ARCHITECTURE, Architecture, gpt2_config
from training.objective import token_losses, word_masks
from training.optim import build_optimizer, learning_rate
from training.train import METRICS_COLUMNS, load_resume_state, progress_line, run_config, save_resume_state

LOSS_COLUMNS: tuple[str, ...] = ("step", "learning_rate", "loss", "loss_head_initial", "loss_head_final", "seconds")


def run_dir(out: Path, vocabulary_name: str, seed: int, schedule: str = DECAY, architecture: Architecture = PAPER_ARCHITECTURE) -> Path:
    """Folder of a run.

    Examples
    --------
    >>> run_dir(Path("out"), "disjoint", 42, "constant").as_posix()
    'out/runs/disjoint/gpt2-4l2h256d-s42-constant'
    """
    return out / "runs" / vocabulary_name / (f"{architecture.name}-s{seed}" + ("" if schedule == DECAY else f"-{schedule}"))


def build_model(vocabulary_name: str, seed: int, architecture: Architecture = PAPER_ARCHITECTURE) -> GPT2LMHeadModel:
    """The paper's model with the size of the given vocabulary; torch is seeded with the run seed first.

    For the shared vocabulary these are the initial weights of ``training.model.build_model``. For the disjoint one
    they are different draws: the embedding matrix has another size, so equal seeds are not counterparts.
    """
    config = gpt2_config(architecture)
    config.vocab_size = len(vocabulary(vocabulary_name))
    torch.manual_seed(seed)
    return GPT2LMHeadModel(config)


def save_checkpoint(model: GPT2LMHeadModel, vocabulary_name: str, folder: Path) -> None:
    """Write the model and a word-level tokenizer of its vocabulary."""
    core = Tokenizer(models.WordLevel({token: i for i, token in enumerate(vocabulary(vocabulary_name).tokens)}, unk_token=None))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    model.save_pretrained(folder)
    PreTrainedTokenizerFast(tokenizer_object=core, bos_token=BOS, pad_token=PAD, sep_token=SEP,
                            model_max_length=N_POSITIONS).save_pretrained(folder)


def build_scheduler(optimizer: torch.optim.Optimizer, schedule: str) -> torch.optim.lr_scheduler.LambdaLR:
    """The paper's schedule, or for ``constant`` the same one held at its value of step 50,000, the peak rate."""
    last = TOTAL_STEPS if schedule == DECAY else BRANCH_STEP
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(min(step, last)) / LEARNING_RATE)


def training_step(model: GPT2LMHeadModel, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler,
                  ids: Int[Tensor, "sentence position"], offsets: Int[Tensor, " sentence"]) -> Tensor:
    """One update, as ``training.train.training_step``; returns the three losses as one tensor that stays on the device.

    The masked means are sums over the whole tensor, which needs no synchronisation with the GPU. They equal the paper's
    up to the rounding of a float32 sum.
    """
    per_token, _ = token_losses(model, ids, offsets)
    head_initial, head_final = (mask[:, 1:].to(per_token.dtype) for mask in word_masks(ids))
    sums = torch.stack([(per_token * head_initial).sum(), (per_token * head_final).sum()])
    counts = torch.stack([head_initial.sum(), head_final.sum()])
    loss = sums.sum() / counts.sum()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    scheduler.step()
    return torch.cat([loss[None], sums / counts]).detach()


def is_finished(folder: Path, steps: int = TOTAL_STEPS) -> bool:
    """Whether the run in ``folder`` was trained to ``steps`` and wrote everything; a shorter trial run does not count."""
    done = folder / "DONE"
    return done.is_file() and int(done.read_text()) >= steps


def train(
    vocabulary_name: str, seed: int, schedule: str, out: Path, cache: Path, device: str | None = None, steps: int = TOTAL_STEPS,
    architecture: Architecture = PAPER_ARCHITECTURE, evaluation: EvaluationData | None = None,
    evaluation_steps: tuple[int, ...] = EVALUATION_STEPS, branch_step: int = BRANCH_STEP,
) -> Path:
    """Train one run, continuing from its ``resume.pt`` if there is one; a finished run is left alone.

    Parameters
    ----------
    vocabulary_name, seed, schedule
        Which run.
    out : Path
        Output folder of the experiment.
    cache : Path
        A finished batch cache of at least ``steps`` steps.
    device : str or None
        Default the GPU if there is one.
    steps : int
        Last step; it is always evaluated and saved. Below 75,000 the run is the beginning of the full one.
    architecture, evaluation, evaluation_steps, branch_step
        Changed by the tests only.

    Returns
    -------
    Path
        The run folder.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}")
    folder = run_dir(out, vocabulary_name, seed, schedule, architecture)
    if is_finished(folder, steps):
        print(f"finished already: {folder}", flush=True)
        return folder
    (folder / "DONE").unlink(missing_ok=True)                    # left by a shorter trial run, which is trained again from the start
    if not batchcache.is_complete(cache, steps):
        raise FileNotFoundError(f"no complete batch cache of {steps} steps in {cache}; run experiments/exp6/run_cache.py")
    branch = run_dir(out, vocabulary_name, seed, DECAY, architecture) / f"state_step{branch_step:06d}.pt"
    if schedule == CONSTANT and not branch.is_file():
        raise FileNotFoundError(f"the constant run continues the decay run of its seed, which has not written {branch}")
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    folder.mkdir(parents=True, exist_ok=True)
    marks = {step for step in evaluation_steps if step <= steps} | {steps}

    evaluation = evaluation or encode_evaluation_sets(PAPER_MIXTURE)
    evaluation_ids = convert(evaluation.ids.to(target), vocabulary_name)
    model = build_model(vocabulary_name, seed, architecture).to(target).train()
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer, schedule)
    config = run_config(PAPER_MIXTURE, architecture, seed, steps, str(target))
    for key in ("eval_every", "checkpoint_every"):          # replaced by the list of steps
        config.pop(key)
    config |= {"experiment": "exp6", "run": folder.name, "vocabulary": vocabulary_name, "vocab_size": model.config.vocab_size,
               "schedule": schedule, "evaluation_steps": sorted(marks), "train_padding": TRAIN_LENGTH,
               "branch_step": branch_step if schedule == CONSTANT else None,
               "device_name": torch.cuda.get_device_name(target) if target.type == "cuda" else target.type}
    (folder / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")

    resume, metrics, losses_path = folder / "resume.pt", folder / "metrics.csv", folder / "losses.csv"
    done, elapsed = 0, 0.0
    if resume.is_file():
        done, elapsed = load_resume_state(resume, model, optimizer, scheduler)
        print(f"resuming after step {done}", flush=True)
    elif schedule == CONSTANT:
        done, _ = load_resume_state(branch, model, optimizer, scheduler)
    for path, columns in ((metrics, METRICS_COLUMNS), (losses_path, LOSS_COLUMNS)):
        kept = [row for row in read_rows(path) if int(row["step"]) <= done] if resume.is_file() and path.is_file() else []
        path.unlink(missing_ok=True)
        if kept:
            write_rows(path, kept, columns)

    start = time.time() - elapsed
    window, window_steps = torch.zeros(3, device=target), 0

    def record(step: int) -> None:
        """Evaluate and save the model after ``step`` updates."""
        nonlocal window, window_steps
        means = (window / max(window_steps, 1)).tolist() if window_steps else [math.nan] * 3
        if window_steps and not all(math.isfinite(value) for value in means):
            raise FloatingPointError(f"the training loss is not finite before step {step}")
        window, window_steps = torch.zeros(3, device=target), 0
        rate = scheduler.get_last_lr()[0]
        rows = result_rows(evaluation, *evaluate(model, evaluation_ids))
        write_rows(metrics, [{"step": step, **row} for row in rows], METRICS_COLUMNS, append=metrics.is_file())
        seconds = time.time() - start
        write_rows(losses_path, [dict(zip(LOSS_COLUMNS, (step, rate, *means, round(seconds, 1))))], LOSS_COLUMNS, append=losses_path.is_file())
        save_checkpoint(model, vocabulary_name, folder / "checkpoints" / f"step{step:06d}")
        if step == branch_step and schedule == DECAY:
            save_resume_state(folder / f"state_step{branch_step:06d}.pt", model, optimizer, scheduler, step, seconds)
        save_resume_state(resume, model, optimizer, scheduler, step, seconds)      # last: a crash before it repeats the step
        log = {"time/seconds": seconds, "train/lr": rate, **{f"train/{name}": value for name, value in zip(LOSS_COLUMNS[2:5], means)}}
        log |= {f"eval/{subset}/exact_match": mean_over_offsets(by_offset) for subset, by_offset in exact_match(rows).items()}
        print(progress_line(step, log), flush=True)

    if done == 0 and 0 in marks and not resume.is_file():
        record(0)
    for step, ids, offsets in batchcache.batches(cache, done + 1, steps, target, vocabulary_name):
        window += training_step(model, optimizer, scheduler, ids, offsets)
        window_steps += 1
        if step in marks:
            record(step)
    resume.unlink(missing_ok=True)
    (folder / "DONE").write_text(f"{steps}\n")
    return folder
