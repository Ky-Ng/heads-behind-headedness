"""The training batches on disk, generated once and read by every run.

The batch of a step does not depend on the seed or the vocabulary (``training.batches``), and drawing it takes far more
CPU time than the GPU needs to train on it. Runs that share one machine therefore read the batches from one file.

    <folder>/ids.npy        uint16 [step, sentence, position]: paper token ids, step 1 first, 66 positions
    <folder>/offsets.npy    uint8  [step, sentence]: position offsets
    <folder>/meta.json      written last: its presence says that the cache is complete
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Int
from torch import Tensor

from experiments.exp6.config import SHARED, TRAIN_LENGTH
from experiments.exp6.vocabulary import convert
from grammar.constructions import PAPER_MIXTURE, mixture_name
from grammar.datasets import SEED
from training.batches import training_batch
from training.config import BATCH_SIZE, TOTAL_STEPS

CHUNK_STEPS: int = 250
"""Steps written per task when the cache is built, and moved to the GPU at a time when it is read."""


def _write_chunk(task: tuple[str, int, int]) -> int:
    """Generate steps ``first .. last`` into the arrays of a cache folder."""
    folder, first, last = task
    torch.set_num_threads(1)
    ids = np.load(Path(folder) / "ids.npy", mmap_mode="r+")
    offsets = np.load(Path(folder) / "offsets.npy", mmap_mode="r+")
    for step in range(first, last + 1):
        batch = training_batch(step)
        if bool(batch.ids[:, TRAIN_LENGTH:].any()):
            raise ValueError(f"step {step} has a sequence longer than {TRAIN_LENGTH} tokens")
        ids[step - 1] = batch.ids[:, :TRAIN_LENGTH].numpy()
        offsets[step - 1] = batch.offsets.numpy()
    ids.flush()
    offsets.flush()
    return last - first + 1


def expected_meta(steps: int) -> dict[str, object]:
    """What ``meta.json`` of a complete cache of ``steps`` steps says."""
    return {"steps": steps, "batch_size": BATCH_SIZE, "length": TRAIN_LENGTH, "data_seed": SEED, "mixture": mixture_name(PAPER_MIXTURE)}


def is_complete(folder: Path, steps: int = TOTAL_STEPS) -> bool:
    """Whether ``folder`` holds a finished cache of at least ``steps`` steps of this data."""
    path = folder / "meta.json"
    if not path.is_file():
        return False
    meta = json.loads(path.read_text())
    return meta["steps"] >= steps and meta == expected_meta(meta["steps"])


def build(folder: Path, steps: int = TOTAL_STEPS, workers: int | None = None) -> Path:
    """Generate the batches of steps ``1 .. steps`` into ``folder``; does nothing if they are there."""
    if is_complete(folder, steps):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    np.lib.format.open_memmap(folder / "ids.npy", mode="w+", dtype=np.uint16, shape=(steps, BATCH_SIZE, TRAIN_LENGTH)).flush()
    np.lib.format.open_memmap(folder / "offsets.npy", mode="w+", dtype=np.uint8, shape=(steps, BATCH_SIZE)).flush()
    tasks = [(str(folder), first, min(first + CHUNK_STEPS - 1, steps)) for first in range(1, steps + 1, CHUNK_STEPS)]
    done, start = 0, time.time()
    with get_context("spawn").Pool(workers or os.cpu_count()) as pool:
        for i, count in enumerate(pool.imap_unordered(_write_chunk, tasks), 1):
            done += count
            if i % 20 == 0 or done == steps:
                print(f"batch cache: {done:,} of {steps:,} steps, {time.time() - start:.0f} s", flush=True)
    partial = folder / "meta.json.tmp"
    partial.write_text(json.dumps(expected_meta(steps), indent=2) + "\n")
    partial.replace(folder / "meta.json")
    return folder


def batches(folder: Path, first: int, last: int, device: torch.device, vocabulary_name: str = SHARED,
            ) -> Iterator[tuple[int, Int[Tensor, "sentence position"], Int[Tensor, " sentence"]]]:
    """``(step, ids, offsets)`` of steps ``first .. last`` in order, on ``device``, in the token ids of the vocabulary.

    A whole chunk is moved and converted at once, so a training step does not wait for the CPU.
    """
    ids = np.load(folder / "ids.npy", mmap_mode="r")
    offsets = np.load(folder / "offsets.npy", mmap_mode="r")
    for start in range(first, last + 1, CHUNK_STEPS):
        stop = min(start + CHUNK_STEPS - 1, last)
        chunk_ids = torch.from_numpy(ids[start - 1:stop].astype(np.int32)).to(device).long()
        chunk_ids = convert(chunk_ids.flatten(0, 1), vocabulary_name).view(chunk_ids.shape)
        chunk_offsets = torch.from_numpy(offsets[start - 1:stop].astype(np.int32)).to(device).long()
        for i, step in enumerate(range(start, stop + 1)):
            yield step, chunk_ids[i], chunk_offsets[i]
