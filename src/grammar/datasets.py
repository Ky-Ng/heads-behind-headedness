"""The data of paper Sec 3.2: the online training stream, the frozen evaluation sets, position offsets, and the CSV files.

Training data are not a fixed set. Every training example is drawn fresh
(:func:`sample_training`): a bucket of the stream by weight (one per trained construction, plus
one for intransitive sentences), a frame uniformly within the bucket, fresh words
(``lexicalise.py``), and a position offset. Evaluation data are frozen
(:func:`evaluation_split`): for every frame a fixed number of distinct sentences drawn from a
seed that contains the frame id.

    dev                  sentences of the training frames
    <split>_select       first half of the sentences of every frame of a held-out split
    <split>_report       second half; the half results are reported on

A held-out split is a held-out construction (``subj1_obj0`` is (1,0), ``intransitive_subj1``)
or one of the three depth-3 splits of the "(3,2) structure generalization" test.

Positions. GPT-2 has learned absolute position embeddings, so every sequence is shifted by an
offset: position ``p`` of a sequence gets position id ``p + offset``. Evaluation uses the offsets
:data:`EVAL_OFFSETS`. The position table has :data:`N_POSITIONS` entries, enough for the longest
sequence of any frame at the largest evaluation offset; training offsets are drawn uniformly from
``0 .. train_max_offset(mixture)``, the largest range that keeps the longest training sequence
inside the table.

:func:`write_dataset` writes the frame table as ``frames.csv`` and the evaluation sets and a sample
of the stream as ``filled/*.csv`` (README.md gives the meaning of each column). The files of
``filled/`` equal, byte for byte, the files the research code generated; ``frames.csv`` equals the
research code's file on the columns it keeps (README.md, "Equality with the research code").

The paper states the evaluation offsets and nothing else of this module's constants: the seed,
the sizes of the evaluation sets and the range of the training offsets are the values of the
research code.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

from grammar.constructions import (
    DEPTH3_SPLITS, PAPER_MIXTURE, TRAIN, Construction, construction_label, split_of, split_order, stream_bucket,
    stream_weights,
)
from grammar.frames import FRAMES, frames_by_split, head_final_twins, stream_buckets
from grammar.lexicalise import lexicalise
from grammar.linearise import realise
from grammar.structure import OBJECT_GAP, SUBJECT_GAP, Clause, clause_paths, describe

SEED: int = 0
"""Seed of all data: frame ``F`` of an evaluation set is drawn from ``random.Random(f"{SEED}:{F}")`` and the
stream sample file from ``random.Random(f"{SEED}:train_sample")``. The research code drew the training batch of
step ``t`` from ``random.Random(f"{SEED}:{t}")``. Not stated in the paper; the value of the research code."""
EVAL_OFFSETS: tuple[int, ...] = (0, 50, 99)
"""Position offsets at which every evaluation set is scored (Sec 3.2: "evaluate at the offsets 0, 50, and 99")."""
MIN_PER_FRAME: int = 20
"""Fewest sentences drawn per frame of an evaluation split. Not stated in the paper, which does not describe
the evaluation sets; the value of the research code."""
MIN_PER_SPLIT: int = 2_000
"""Fewest sentences of an evaluation split: splits with few frames draw more sentences per frame. A held-out
split therefore has at least 1,000 sentences in each of its two halves. Not stated in the paper; the value of
the research code."""
MAX_REJECTIONS: int = 100
"""Duplicate sentences :func:`fill` tolerates for one frame before it gives up. Every frame has far more distinct
sentences than are drawn, so the limit is never reached; it only stops an impossible request. Not from the
paper; the value of the research code."""
TRAIN_SAMPLE_SIZE: int = 25_600
"""Rows of ``filled/train_sample.csv``, a frozen sample of the training stream for inspection: 100 batches of
256 (the batch size of Sec 3.2). The file is not used in training; the value is the research code's."""

MAX_SEQUENCE_LENGTH: int = max(f.longest_sequence for f in FRAMES)
"""Tokens of the longest sequence of any frame: 90, a frame with three nested relative clauses on both matrix
nouns and every optional slot filled (44 words per side, ``<bos>`` and ``<sep>``). No sequence of the dataset
is longer, so this is the length to pad a batch to. The longest sequence of a frame of depth <= 2, the only
frames Sec 3.2 trains on, has 66 tokens."""
N_POSITIONS: int = MAX_SEQUENCE_LENGTH + max(EVAL_OFFSETS)
"""Size of the position table of the models: the longest sequence of any frame (:data:`MAX_SEQUENCE_LENGTH`,
90) plus the largest evaluation offset (99) = 189. Equal to ``n_positions`` in the checkpoints' ``config.json``.
The paper does not give the number (Sec 3.2 states the offsets)."""

FRAME_COLUMNS: tuple[str, ...] = (
    "frame_id", "split", "construction", "bucket", "root_vclass", "depth", "n_clauses", "n_rc_sgap", "n_rc_ogap",
    "n_tokens", "longest_sequence", "head_final_twins", "clause_path", "head_initial", "head_final",
)
"""Columns of ``frames.csv``, the frame table of Sec 3.2 as a file (README.md explains each). ``frames.csv``
describes the frames; no experiment reads it."""
FILLED_COLUMNS: tuple[str, ...] = ("frame_id", "frame_split", "subset", "source", "target", "length")
"""Columns of every evaluation file ``filled/<subset>.csv``: ``source`` is the head-initial sentence,
``target`` the head-final one (Sec 2.2: the model translates the first into the second), ``length`` the number
of words per side. The names are the research code's, kept so that the files equal its files byte for byte."""
TRAIN_SAMPLE_COLUMNS: tuple[str, ...] = FILLED_COLUMNS + ("bucket", "offset")
"""Columns of ``filled/train_sample.csv``: an evaluation row plus the stream bucket and the position offset
(Sec 3.2: sequences are shifted during training)."""


@dataclass(frozen=True)
class EvaluationExample:
    """One sentence pair of a frozen evaluation set.

    Parameters
    ----------
    frame_id : str
    split : str
        Split of the frame: ``"train"``, a held-out construction, or a depth-3 split.
    subset : str
        The evaluation set the pair belongs to: ``dev``, ``<split>_select`` or ``<split>_report``.
    head_initial : tuple[str, ...]
        The words of the English sentence.
    head_final : tuple[str, ...]
        The words of the Zapanese sentence.

    Examples
    --------
    >>> example = evaluation_split("subj1_obj0")["subj1_obj0_report"][0]
    >>> example.frame_id, example.split, example.subset
    ('F006', 'subj1_obj0', 'subj1_obj0_report')
    >>> " ".join(example.head_initial)
    'the nice foxes who wait gently watch gently this icy zebra'
    >>> " ".join(example.head_final)
    'the gently wait who nice foxes this icy zebra gently watch'
    """

    frame_id: str
    split: str
    subset: str
    head_initial: tuple[str, ...]
    head_final: tuple[str, ...]


@dataclass(frozen=True)
class TrainingExample:
    """One example of the training stream.

    Parameters
    ----------
    frame_id : str
    bucket : str
        The stream bucket the frame was drawn from.
    head_initial : tuple[str, ...]
        The words of the English sentence.
    head_final : tuple[str, ...]
        The words of the Zapanese sentence.
    offset : int
        Position offset of the example, ``0 .. train_max_offset(mixture)``.

    Examples
    --------
    >>> example = sample_training(1, random.Random("0:train_sample"))[0]
    >>> example.frame_id, example.bucket, example.offset
    ('F077', 'subj2_obj1', 111)
    >>> " ".join(example.head_initial)  # doctest: +NORMALIZE_WHITESPACE
    'every zany owl which the wild quails which this quail observes lift proudly escorts warmly angry zebra which
     lifts oddly this fox'
    >>> " ".join(example.head_final)  # doctest: +NORMALIZE_WHITESPACE
    'every the this quail observes which wild quails proudly lift which zany owl this fox oddly lifts which angry
     zebra warmly escorts'
    """

    frame_id: str
    bucket: str
    head_initial: tuple[str, ...]
    head_final: tuple[str, ...]
    offset: int


def train_max_offset(mixture: frozenset[Construction] = PAPER_MIXTURE) -> int:
    """Largest position offset of the training stream: :data:`N_POSITIONS` minus the longest training sequence.

    With this range the longest training sequence at the largest offset ends on the last entry of
    the position table, so training touches every entry.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    int
        123 for every mixture of the sweep: each trains (2,2), whose longest sequence has 66 tokens.

    Examples
    --------
    >>> N_POSITIONS, train_max_offset()
    (189, 123)
    """
    return N_POSITIONS - max(f.longest_sequence for f in frames_by_split(mixture)[TRAIN])


def sample_training(n: int, rng: random.Random, mixture: frozenset[Construction] = PAPER_MIXTURE) -> list[TrainingExample]:
    """Draw ``n`` examples of the training stream.

    Per example, in this order: a bucket by ``rng.choices`` with ``constructions.stream_weights``;
    a frame by ``rng.choice`` within the bucket; the words (``lexicalise``); the position offset
    by ``rng.randint(0, train_max_offset(mixture))``.

    Parameters
    ----------
    n : int
    rng : random.Random
        Consumed in the order above.
    mixture : frozenset[Construction]

    Returns
    -------
    list[TrainingExample]

    Examples
    --------
    >>> examples = sample_training(300, random.Random(0))
    >>> sorted({e.bucket for e in examples})
    ['intransitive', 'subj0_obj0', 'subj0_obj2', 'subj1_obj2', 'subj2_obj1', 'subj2_obj2']
    >>> all(0 <= e.offset <= 123 for e in examples)
    True
    """
    buckets = stream_buckets(mixture)
    names, weights = zip(*stream_weights(mixture).items())
    max_offset = train_max_offset(mixture)
    examples = []
    for _ in range(n):
        bucket = rng.choices(names, weights)[0]
        frame = rng.choice(buckets[bucket])
        pair = realise(frame.clause, lexicalise(frame.clause, rng))
        examples.append(TrainingExample(frame.frame_id, bucket, pair.head_initial, pair.head_final, rng.randint(0, max_offset)))
    return examples


def fillings_per_frame(n_frames: int) -> int:
    """Sentences drawn for every frame of an evaluation split with ``n_frames`` frames.

    Parameters
    ----------
    n_frames : int

    Returns
    -------
    int
        ``max(MIN_PER_FRAME, ceil(MIN_PER_SPLIT / n_frames))``, rounded up to an even number so that
        the select and report halves are equal.

    Examples
    --------
    >>> [fillings_per_frame(n) for n in (86, 9, 3, 6, 132)]
    [24, 224, 668, 334, 20]
    """
    n = max(MIN_PER_FRAME, math.ceil(MIN_PER_SPLIT / n_frames))
    return n + n % 2


def fill(clause: Clause, n: int, rng: random.Random) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Draw ``n`` distinct sentence pairs of one frame.

    Pairs are drawn one after another from ``rng``; a pair whose head-initial sentence was
    already drawn is rejected and drawn again.

    Parameters
    ----------
    clause : Clause
        The matrix clause of the frame.
    n : int
    rng : random.Random

    Returns
    -------
    list[tuple[tuple[str, ...], tuple[str, ...]]]
        ``(head-initial words, head-final words)``, in draw order.

    Raises
    ------
    RuntimeError
        If more than :data:`MAX_REJECTIONS` pairs were rejected before ``n`` distinct ones were drawn.

    Examples
    --------
    >>> from grammar.frames import frame
    >>> fill(frame("F001").clause, 2, random.Random("0:F001"))  # doctest: +NORMALIZE_WHITESPACE
    [(('the', 'young', 'yak', 'sleeps', 'gently'), ('the', 'young', 'yak', 'gently', 'sleeps')),
     (('these', 'rabbits', 'blink'), ('these', 'rabbits', 'blink'))]
    """
    pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    seen: set[tuple[str, ...]] = set()
    rejections = 0
    while len(pairs) < n:
        pair = realise(clause, lexicalise(clause, rng))
        if pair.head_initial in seen:
            rejections += 1
            if rejections > MAX_REJECTIONS:
                raise RuntimeError(f"could not draw {n} distinct sentences")
            continue
        seen.add(pair.head_initial)
        pairs.append((pair.head_initial, pair.head_final))
    return pairs


def subsets_of(split: str) -> tuple[str, ...]:
    """Names of the evaluation sets of one split.

    Parameters
    ----------
    split : str

    Returns
    -------
    tuple[str, ...]
        ``("dev",)`` for the training split, ``("<split>_select", "<split>_report")`` otherwise.

    Examples
    --------
    >>> subsets_of("train"), subsets_of("subj1_obj0")
    (('dev',), ('subj1_obj0_select', 'subj1_obj0_report'))
    """
    return ("dev",) if split == TRAIN else (f"{split}_select", f"{split}_report")


def evaluation_split(split: str, mixture: frozenset[Construction] = PAPER_MIXTURE) -> dict[str, list[EvaluationExample]]:
    """The frozen evaluation sets of one split.

    Every frame of the split gets ``fillings_per_frame(number of frames)`` distinct sentences
    from ``random.Random(f"{SEED}:{frame_id}")``, so the sentences of a frame do not depend on
    which other frames exist. For a held-out split the first half of each frame's sentences goes
    to ``<split>_select`` and the second half to ``<split>_report``.

    Parameters
    ----------
    split : str
        One of ``constructions.split_order(mixture)``.
    mixture : frozenset[Construction]

    Returns
    -------
    dict[str, list[EvaluationExample]]
        Evaluation set name -> examples, frames in id order, sentences in draw order.

    Examples
    --------
    >>> sets = evaluation_split("subj1_obj0"); {name: len(rows) for name, rows in sets.items()}
    {'subj1_obj0_select': 1002, 'subj1_obj0_report': 1002}
    >>> len(evaluation_split("train")["dev"])
    2064
    """
    frames = frames_by_split(mixture)[split]
    subsets = subsets_of(split)
    n = fillings_per_frame(len(frames))
    per_subset = n // len(subsets)
    out: dict[str, list[EvaluationExample]] = {subset: [] for subset in subsets}
    for frame in frames:
        pairs = fill(frame.clause, n, random.Random(f"{SEED}:{frame.frame_id}"))
        for k, subset in enumerate(subsets):
            out[subset] += [EvaluationExample(frame.frame_id, split, subset, head_initial, head_final)
                            for head_initial, head_final in pairs[k * per_subset:(k + 1) * per_subset]]
    return out


def evaluation_sets(mixture: frozenset[Construction] = PAPER_MIXTURE) -> dict[str, list[EvaluationExample]]:
    """Every frozen evaluation set of a mixture.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    dict[str, list[EvaluationExample]]
        Evaluation set name -> examples: the sets of every split (:func:`subsets_of`), splits in the order of
        ``constructions.split_order(mixture)``.

    Examples
    --------
    >>> sets = evaluation_sets()
    >>> sum(len(rows) for rows in sets.values()), len(sets["rc_rc_rc_matrix_both_report"])
    (20016, 1440)
    """
    out: dict[str, list[EvaluationExample]] = {}
    for split in split_order(mixture):
        out.update(evaluation_split(split, mixture))
    return out


def frame_rows(mixture: frozenset[Construction] = PAPER_MIXTURE) -> list[dict[str, str]]:
    """The rows of ``frames.csv`` for a training mixture: one per frame, keys :data:`FRAME_COLUMNS`.

    Only ``split`` and ``bucket`` depend on the mixture.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    list[dict[str, str]]
        506 rows in frame-id order.

    Examples
    --------
    >>> row = frame_rows()[6]
    >>> row["frame_id"], row["split"], row["construction"], row["bucket"], row["clause_path"]
    ('F007', 'subj1_obj0', '(1,0)', '', 'S:V_dp, S.subj.rc_sgap:V_dp')
    >>> row["head_initial"], row["n_tokens"], row["longest_sequence"], row["head_final_twins"]
    ('the aardvark which bites the bird admires the cat', '9', '30', 'F008')
    """
    rows = []
    for frame in FRAMES:
        split = split_of(frame.clause, mixture)
        head_initial, head_final = frame.bare_example
        gaps = [clause.gap for _, clause in clause_paths(frame.clause)]
        rows.append({
            "frame_id": frame.frame_id,
            "split": split,
            "construction": f"depth 3: {split}" if split in DEPTH3_SPLITS else construction_label(frame.construction),
            "bucket": stream_bucket(frame.clause) if split == TRAIN else "",
            "root_vclass": frame.clause.vclass,
            "depth": str(frame.depth),
            "n_clauses": str(len(gaps)),
            "n_rc_sgap": str(gaps.count(SUBJECT_GAP)),
            "n_rc_ogap": str(gaps.count(OBJECT_GAP)),
            "n_tokens": str(len(head_initial.split())),
            "longest_sequence": str(frame.longest_sequence),
            "head_final_twins": ", ".join(head_final_twins(frame.frame_id)),
            "clause_path": describe(frame.clause),
            "head_initial": head_initial,
            "head_final": head_final,
        })
    return rows


def evaluation_rows(examples: list[EvaluationExample]) -> list[dict[str, str]]:
    """Evaluation examples as rows of a ``filled/<subset>.csv`` file, keys :data:`FILLED_COLUMNS`.

    Parameters
    ----------
    examples : list[EvaluationExample]

    Returns
    -------
    list[dict[str, str]]

    Examples
    --------
    >>> evaluation_rows(evaluation_split("train")["dev"][:1])  # doctest: +NORMALIZE_WHITESPACE
    [{'frame_id': 'F001', 'frame_split': 'train', 'subset': 'dev', 'source': 'the young yak sleeps gently',
      'target': 'the young yak gently sleeps', 'length': '5'}]
    """
    return [{"frame_id": e.frame_id, "frame_split": e.split, "subset": e.subset, "source": " ".join(e.head_initial),
             "target": " ".join(e.head_final), "length": str(len(e.head_initial))} for e in examples]


def train_sample_rows(mixture: frozenset[Construction] = PAPER_MIXTURE) -> list[dict[str, str]]:
    """The rows of ``filled/train_sample.csv``: :data:`TRAIN_SAMPLE_SIZE` examples of the stream from ``random.Random(f"{SEED}:train_sample")``.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    list[dict[str, str]]
        Keys :data:`TRAIN_SAMPLE_COLUMNS`.

    Examples
    --------
    >>> row = train_sample_rows()[1]; row["frame_id"], row["bucket"], row["offset"], row["length"]
    ('F064', 'subj2_obj1', '50', '18')
    """
    examples = sample_training(TRAIN_SAMPLE_SIZE, random.Random(f"{SEED}:train_sample"), mixture)
    return [{"frame_id": e.frame_id, "frame_split": TRAIN, "subset": "train_sample",
             "source": " ".join(e.head_initial), "target": " ".join(e.head_final), "length": str(len(e.head_initial)),
             "bucket": e.bucket, "offset": str(e.offset)} for e in examples]


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> Path:
    """Write rows as a CSV file with a header.

    Parameters
    ----------
    path : Path
    columns : tuple[str, ...]
    rows : list[dict[str, str]]

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _write_csv(Path(tmp) / "x.csv", ("a", "b"), [{"a": "1", "b": "(0,0)"}]).read_text().splitlines()
    ['a,b', '1,"(0,0)"']
    """
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_dataset(out_dir: Path, mixture: frozenset[Construction] = PAPER_MIXTURE) -> dict[str, Path]:
    """Write the dataset of a training mixture: ``frames.csv``, every ``filled/<subset>.csv``, ``filled/train_sample.csv``.

    Parameters
    ----------
    out_dir : Path
        Created if missing; files of the same names are overwritten.
    mixture : frozenset[Construction]

    Returns
    -------
    dict[str, Path]
        ``"frames"``, every evaluation set name, and ``"train_sample"`` -> the file written.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     paths = write_dataset(Path(tmp))
    ...     list(paths)[:3], len(paths), paths["dev"].relative_to(tmp).as_posix()
    (['frames', 'dev', 'subj1_obj1_select'], 19, 'filled/dev.csv')
    """
    filled = Path(out_dir) / "filled"
    filled.mkdir(parents=True, exist_ok=True)
    paths = {"frames": _write_csv(Path(out_dir) / "frames.csv", FRAME_COLUMNS, frame_rows(mixture))}
    for subset, examples in evaluation_sets(mixture).items():
        paths[subset] = _write_csv(filled / f"{subset}.csv", FILLED_COLUMNS, evaluation_rows(examples))
    paths["train_sample"] = _write_csv(filled / "train_sample.csv", TRAIN_SAMPLE_COLUMNS, train_sample_rows(mixture))
    return paths
