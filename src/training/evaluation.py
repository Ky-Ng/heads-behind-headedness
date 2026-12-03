"""Evaluation of paper Sec 3.2: teacher-forced exact match on the frozen evaluation sets at three position offsets.

"We [...] evaluate at the offsets 0, 50, and 99." A sentence counts as translated correctly at an offset when,
given the head-initial sentence, ``<sep>`` and the gold head-final prefix, the most likely next token is the
gold one at every head-final position. The translation has as many words as the source and there is no
end-of-sequence token, so this is what greedy decoding to the gold length would produce. The number reported
for an evaluation set is the mean over its sentences and over the three offsets.

The evaluation sets are those of the grammar (``grammar.datasets.evaluation_sets``): ``dev`` (frozen sentences
of the training frames) and, for every held-out construction and each of the three depth-3 splits, a
``_select`` and a ``_report`` half. The research repository's result tables gave, next to the last step, the
``_report`` half at the step where the ``_select`` half was highest; this repository reports the last step only,
so both halves are scored and stored and the tables use the ``_report`` half. Results are stored per evaluation set, frame and offset
(:data:`RESULT_COLUMNS`); ``train.py`` appends them, with the step, to a run's ``metrics.csv``.
"""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from grammar.constructions import (
    DEPTH3_SPLITS, INTRANSITIVE_CONSTRUCTIONS, PAPER_MIXTURE, TRANSITIVE_CONSTRUCTIONS, Construction,
    construction_label, split_name,
)
from grammar.datasets import EVAL_OFFSETS, evaluation_sets
from training.batches import encode
from training.config import EVAL_BATCH_SIZE
from training.objective import token_losses, word_masks

if TYPE_CHECKING:  # only named in annotations; importing it loads all of transformers' GPT-2 code
    from transformers import GPT2LMHeadModel

REPOSITORY: Path = Path(__file__).resolve().parents[2]
"""Root of the repository. A results file names a checkpoint inside it by its path from here, so that no absolute
path is written."""

RESULT_COLUMNS: tuple[str, ...] = ("subset", "frame_id", "offset", "n", "exact_match", "token_accuracy")
"""Columns of the results of one evaluation, one row per evaluation set, frame and offset: evaluation set, frame,
position offset, number of sentences, the fraction of them translated exactly, and the mean fraction of head-final
tokens predicted correctly. The header of ``exact_match_by_frame.csv``."""

POOLED_COLUMNS: tuple[str, ...] = ("subset", "offset", "n", "exact_match", "token_accuracy")
"""Columns of results pooled over the frames of an evaluation set (:func:`pool_frames`), one row per evaluation set
and offset: :data:`RESULT_COLUMNS` without the frame."""


@dataclass(frozen=True)
class EvaluationData:
    """Every sentence of the frozen evaluation sets of a mixture, encoded once.

    Parameters
    ----------
    subsets : tuple[str, ...]
        Evaluation set of every sentence; sentences of one set are contiguous, sets in the grammar's order.
    frame_ids : tuple[str, ...]
        Frame of every sentence.
    ids : Int[Tensor, "sentence sequence"]
        Padded token ids (``batches.encode``).

    Examples
    --------
    >>> data = encode_evaluation_sets()
    >>> len(data.subsets), tuple(data.ids.shape), data.subsets[0], data.frame_ids[0]
    (20016, (20016, 90), 'dev', 'F001')
    """

    subsets: tuple[str, ...]
    frame_ids: tuple[str, ...]
    ids: Int[Tensor, "sentence sequence"]


def encode_evaluation_sets(mixture: frozenset[Construction] = PAPER_MIXTURE) -> EvaluationData:
    """Encode the frozen evaluation sets of a training mixture.

    Parameters
    ----------
    mixture : frozenset[Construction]
        Training mixture; it decides which constructions are held out. Default the paper's.

    Returns
    -------
    EvaluationData
        20,016 sentences in 17 sets for the paper's mixture.

    Examples
    --------
    >>> data = encode_evaluation_sets()
    >>> list(dict.fromkeys(data.subsets))[:3]
    ['dev', 'subj1_obj1_select', 'subj1_obj1_report']
    """
    examples = [example for subset in evaluation_sets(mixture).values() for example in subset]
    return EvaluationData(
        tuple(example.subset for example in examples),
        tuple(example.frame_id for example in examples),
        torch.tensor([encode(example.head_initial, example.head_final) for example in examples], dtype=torch.long),
    )


@torch.no_grad()
def evaluate(
    model: GPT2LMHeadModel, ids: Int[Tensor, "sentence sequence"], offsets: Sequence[int] = EVAL_OFFSETS,
    batch_size: int = EVAL_BATCH_SIZE,
) -> tuple[Bool[np.ndarray, "offset sentence"], Float[np.ndarray, "offset sentence"]]:
    """Score every sentence at every position offset, one forward pass per sentence and offset.

    Parameters
    ----------
    model : GPT2LMHeadModel
        Left in the mode (training or evaluation) it came in.
    ids : Int[Tensor, "sentence sequence"]
        Padded token ids, on any device.
    offsets : Sequence[int]
        Position offsets; default (0, 50, 99).
    batch_size : int

    Returns
    -------
    exact : Bool[np.ndarray, "offset sentence"]
        Whether the most likely token equals the gold token at every head-final position.
    token_accuracy : Float[np.ndarray, "offset sentence"]
        Fraction of head-final positions with the gold token most likely; float32.

    Examples
    --------
    >>> from training.model import Architecture, build_model
    >>> model = build_model(Architecture(1, 1, 8, 16), seed=0)
    >>> ids = torch.tensor([encode(["cats", "sleep"], ["cats", "sleep"])])
    >>> exact, token_accuracy = evaluate(model, ids)
    >>> exact.shape, exact.dtype, token_accuracy.shape, token_accuracy.dtype
    ((3, 1), dtype('bool'), (3, 1), dtype('float32'))
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    n = ids.shape[0]
    exact = np.zeros((len(offsets), n), dtype=bool)
    token_accuracy = np.zeros((len(offsets), n), dtype=np.float32)
    for oi, offset in enumerate(offsets):
        for start in range(0, n, batch_size):
            batch = ids[start:start + batch_size].to(device)
            _, logits = token_losses(model, batch, torch.full((batch.shape[0],), int(offset), dtype=torch.long, device=device))
            is_head_final = word_masks(batch)[1][:, 1:]
            correct = (logits.argmax(-1) == batch[:, 1:]) & is_head_final
            n_head_final = is_head_final.sum(1)
            rows = slice(start, start + batch.shape[0])
            exact[oi, rows] = (correct.sum(1) == n_head_final).cpu().numpy()
            token_accuracy[oi, rows] = (correct.sum(1) / n_head_final.clamp(min=1)).cpu().numpy()
    if was_training:
        model.train()
    return exact, token_accuracy


def result_rows(
    data: EvaluationData, exact: Bool[np.ndarray, "offset sentence"], token_accuracy: Float[np.ndarray, "offset sentence"],
    offsets: Sequence[int] = EVAL_OFFSETS,
) -> list[dict[str, object]]:
    """Results of one evaluation per evaluation set, frame and offset.

    Parameters
    ----------
    data : EvaluationData
    exact : Bool[np.ndarray, "offset sentence"]
    token_accuracy : Float[np.ndarray, "offset sentence"]
        Both from :func:`evaluate` on ``data.ids``.
    offsets : Sequence[int]
        The offsets ``exact`` was computed at.

    Returns
    -------
    list[dict[str, object]]
        Keys :data:`RESULT_COLUMNS`; evaluation sets in the order of ``data``, frames sorted by id, then offsets.

    Examples
    --------
    >>> data = EvaluationData(("dev", "dev", "dev"), ("F002", "F001", "F002"), torch.zeros(3, 4, dtype=torch.long))
    >>> exact = np.array([[True, False, False], [True, True, True]])
    >>> token_accuracy = np.array([[1.0, 0.5, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    >>> for row in result_rows(data, exact, token_accuracy, offsets=(0, 50)):
    ...     print(row)
    {'subset': 'dev', 'frame_id': 'F001', 'offset': 0, 'n': 1, 'exact_match': 0.0, 'token_accuracy': 0.5}
    {'subset': 'dev', 'frame_id': 'F001', 'offset': 50, 'n': 1, 'exact_match': 1.0, 'token_accuracy': 1.0}
    {'subset': 'dev', 'frame_id': 'F002', 'offset': 0, 'n': 2, 'exact_match': 0.5, 'token_accuracy': 0.5}
    {'subset': 'dev', 'frame_id': 'F002', 'offset': 50, 'n': 2, 'exact_match': 1.0, 'token_accuracy': 1.0}
    """
    sentences: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, (subset, frame_id) in enumerate(zip(data.subsets, data.frame_ids)):
        sentences[subset][frame_id].append(i)
    rows: list[dict[str, object]] = []
    for subset, by_frame in sentences.items():
        for frame_id in sorted(by_frame):
            selected = np.asarray(by_frame[frame_id])
            for oi, offset in enumerate(offsets):
                rows.append({
                    "subset": subset, "frame_id": frame_id, "offset": offset, "n": len(selected),
                    "exact_match": float(exact[oi, selected].mean()),
                    "token_accuracy": float(token_accuracy[oi, selected].mean()),
                })
    return rows


def pool_frames(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Pool per-frame results over the frames of every evaluation set: one row per evaluation set and offset.

    Parameters
    ----------
    rows : Sequence[Mapping[str, object]]
        Rows of one evaluation (:func:`result_rows`, or rows read back from a CSV file: values may be strings).

    Returns
    -------
    list[dict[str, object]]
        Keys :data:`POOLED_COLUMNS`, in the order the (evaluation set, offset) pairs first occur. ``n`` is the
        number of sentences of the evaluation set; the two rates are means over its sentences (frames weighted by
        their number of sentences).

    Examples
    --------
    >>> rows = [{"subset": "dev", "frame_id": "F001", "offset": 0, "n": 1, "exact_match": 0.0, "token_accuracy": 0.5},
    ...         {"subset": "dev", "frame_id": "F002", "offset": 0, "n": 3, "exact_match": 1.0, "token_accuracy": 1.0}]
    >>> pool_frames(rows)
    [{'subset': 'dev', 'offset': 0, 'n': 4, 'exact_match': 0.75, 'token_accuracy': 0.875}]
    """
    totals: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for row in rows:
        total = totals[str(row["subset"]), int(row["offset"])]
        n = int(row["n"])
        total[0] += n
        total[1] += n * float(row["exact_match"])
        total[2] += n * float(row["token_accuracy"])
    return [{"subset": subset, "offset": offset, "n": int(n), "exact_match": exact / n, "token_accuracy": accuracy / n}
            for (subset, offset), (n, exact, accuracy) in totals.items()]


def exact_match(rows: Sequence[Mapping[str, object]]) -> dict[str, dict[int, float]]:
    """Exact match of every evaluation set at every offset, from per-frame rows.

    Parameters
    ----------
    rows : Sequence[Mapping[str, object]]
        Rows of one evaluation (:func:`result_rows`, or rows read back from a CSV file).

    Returns
    -------
    dict[str, dict[int, float]]
        Evaluation set -> offset -> fraction of its sentences translated exactly (:func:`pool_frames`). The mean
        over the offsets is :func:`mean_over_offsets`.

    Examples
    --------
    >>> rows = [{"subset": "dev", "frame_id": "F001", "offset": 0, "n": 1, "exact_match": 0.0, "token_accuracy": 0.5},
    ...         {"subset": "dev", "frame_id": "F002", "offset": 0, "n": 3, "exact_match": 1.0, "token_accuracy": 1.0},
    ...         {"subset": "dev", "frame_id": "F001", "offset": 50, "n": 1, "exact_match": 1.0, "token_accuracy": 1.0},
    ...         {"subset": "dev", "frame_id": "F002", "offset": 50, "n": 3, "exact_match": 1.0, "token_accuracy": 1.0}]
    >>> exact_match(rows)
    {'dev': {0: 0.75, 50: 1.0}}
    """
    scores: dict[str, dict[int, float]] = defaultdict(dict)
    for row in pool_frames(rows):
        scores[row["subset"]][row["offset"]] = row["exact_match"]
    return dict(scores)


def mean_over_offsets(by_offset: Mapping[int, float]) -> float:
    """The reported exact match of an evaluation set: the mean over the position offsets.

    Every offset scores the same sentences, so this is also the mean over all (sentence, offset) pairs.

    Parameters
    ----------
    by_offset : Mapping[int, float]
        Offset -> exact match (one entry of :func:`exact_match`).

    Returns
    -------
    float

    Examples
    --------
    >>> mean_over_offsets({0: 0.75, 50: 1.0, 99: 0.5})
    0.75
    """
    return sum(by_offset.values()) / len(by_offset)


def split_label(split: str) -> str:
    """The paper's name of an evaluation split: its construction, or what the split holds.

    Parameters
    ----------
    split : str
        ``dev``, a held-out construction (``subj1_obj0``, ``intransitive_subj1``) or a depth-3 split.

    Returns
    -------
    str

    Examples
    --------
    >>> [split_label(split) for split in ("dev", "subj1_obj0", "intransitive_subj1", "rc_rc_rc_matrix_both")]
    ['training frames', '(1,0)', 'intransitive (1)', 'depth 3, both']
    """
    labels = {split_name(c): construction_label(c) for c in (*TRANSITIVE_CONSTRUCTIONS, *INTRANSITIVE_CONSTRUCTIONS)}
    labels.update({name: "depth 3, " + name.removeprefix("rc_rc_rc_matrix_") for name in DEPTH3_SPLITS})
    labels["dev"] = "training frames"
    return labels[split]


def markdown_table(header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    """A Markdown table.

    Parameters
    ----------
    header : Sequence[str]
        Column titles.
    body : Sequence[Sequence[str]]
        The cells of every row.

    Returns
    -------
    str
        Without a final line end.

    Examples
    --------
    >>> print(markdown_table(["a", "b"], [["1", "2"]]))
    | a | b |
    |---|---|
    | 1 | 2 |
    """
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(cells) + " |" for cells in body])


def exact_match_table(rows: Sequence[Mapping[str, object]]) -> str:
    """The exact match of every evaluation set as a Markdown table: one column per offset and their mean, in percent.

    Parameters
    ----------
    rows : Sequence[Mapping[str, object]]
        Rows of one evaluation (:func:`result_rows`).

    Returns
    -------
    str

    Examples
    --------
    >>> rows = [{"subset": "subj1_obj0_report", "frame_id": "F006", "offset": 0, "n": 4, "exact_match": 0.75, "token_accuracy": 0.9},
    ...         {"subset": "subj1_obj0_report", "frame_id": "F006", "offset": 50, "n": 4, "exact_match": 1.0, "token_accuracy": 1.0}]
    >>> print(exact_match_table(rows))
    | Evaluation set | Holds | Sentences | Offset 0 | Offset 50 | Mean |
    |---|---|---|---|---|---|
    | `subj1_obj0_report` | (1,0) | 4 | 75.00 | 100.00 | 87.50 |
    """
    pooled = pool_frames(rows)
    sentences = {row["subset"]: row["n"] for row in pooled}
    scores = exact_match(rows)
    offsets = list(next(iter(scores.values())))
    body = []
    for subset, by_offset in scores.items():
        split = subset.removesuffix("_select").removesuffix("_report")
        body.append([f"`{subset}`", split_label(split), str(sentences[subset]),
                     *(f"{100 * by_offset[offset]:.2f}" for offset in offsets), f"{100 * mean_over_offsets(by_offset):.2f}"])
    return markdown_table(["Evaluation set", "Holds", "Sentences", *(f"Offset {offset}" for offset in offsets), "Mean"], body)


def checkpoint_label(checkpoint: Path) -> str:
    """How a results file names the checkpoint it was computed from: its path inside the repository, else its last two folders.

    Parameters
    ----------
    checkpoint : Path

    Returns
    -------
    str

    Examples
    --------
    >>> checkpoint_label(REPOSITORY / "artifacts" / "checkpoints" / "gpt2-4l2h256d-s42" / "step075000")
    'artifacts/checkpoints/gpt2-4l2h256d-s42/step075000'
    >>> checkpoint_label(Path("/data/runs/gpt2-4l2h256d-s43/checkpoints/step075000"))
    'checkpoints/step075000'
    """
    checkpoint = checkpoint.resolve()
    if checkpoint.is_relative_to(REPOSITORY):
        return checkpoint.relative_to(REPOSITORY).as_posix()
    return "/".join(checkpoint.parts[-2:])


def exact_match_report(rows: Sequence[Mapping[str, object]], checkpoint: Path) -> str:
    """The text of ``exact_match.md``: which checkpoint was evaluated, what the numbers are, and the table.

    Parameters
    ----------
    rows : Sequence[Mapping[str, object]]
        Rows of one evaluation (:func:`result_rows`).
    checkpoint : Path
        Folder of the evaluated checkpoint.

    Returns
    -------
    str

    Examples
    --------
    >>> rows = [{"subset": "subj1_obj0_report", "frame_id": "F006", "offset": 0, "n": 4, "exact_match": 0.75, "token_accuracy": 0.9}]
    >>> text = exact_match_report(rows, REPOSITORY / "artifacts" / "checkpoints" / "gpt2-4l2h256d-s42" / "step075000")
    >>> text.splitlines()[0]
    '# Exact match of `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000`'
    >>> text.splitlines()[-1]
    '| `subj1_obj0_report` | (1,0) | 4 | 75.00 | 75.00 |'
    """
    return (
        f"# Exact match of `{checkpoint_label(checkpoint)}`\n\n"
        "Teacher-forced exact match in percent on the frozen evaluation sets of the paper's training mixture, at the\n"
        "position offsets 0, 50 and 99, and the mean over the offsets (paper Sec 3.2). Every held-out split is scored\n"
        "on two halves of its sentences; the numbers reported for a model are those of the `_report` halves\n"
        "(`src/training/README.md`, \"Evaluation\"). Written by `src/training/run_evaluate.py`.\n\n"
        + exact_match_table(rows) + "\n"
    )


def write_rows(path: Path, rows: Sequence[Mapping[str, object]], columns: Sequence[str], append: bool = False) -> Path:
    """Write result rows to a CSV file, or append them to it.

    The text is built before the file is opened, so a row that does not fit the columns leaves the file as it was.

    Parameters
    ----------
    path : Path
        Its folder is created if missing.
    rows : Sequence[Mapping[str, object]]
        Every row has exactly the keys ``columns``.
    columns : Sequence[str]
        The header, e.g. :data:`RESULT_COLUMNS`.
    append : bool
        Add the rows to an existing file instead of replacing it (the header is written only once).

    Returns
    -------
    Path
        ``path``.

    Raises
    ------
    ValueError
        If a row has a key that is not a column, or lacks one.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = write_rows(Path(tmp) / "metrics.csv", [{"step": 1, "n": 2}], ("step", "n"))
    ...     path = write_rows(path, [{"step": 2, "n": 2}], ("step", "n"), append=True)
    ...     path.read_text().split()
    ['step,n', '1,2', '2,2']
    """
    for row in rows:
        if set(row) != set(columns):
            raise ValueError(f"row keys {tuple(row)} are not the columns {tuple(columns)}")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(columns))
    if not (append and path.exists()):
        writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", newline="") as handle:
        handle.write(buffer.getvalue())
    return path


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file of result rows back; every value is a string.

    Parameters
    ----------
    path : Path

    Returns
    -------
    list[dict[str, str]]

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     read_rows(write_rows(Path(tmp) / "metrics.csv", [{"step": 1, "n": 2}], ("step", "n")))
    [{'step': '1', 'n': '2'}]
    """
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))
