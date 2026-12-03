"""The sweep behind paper Sec 3.2 "Training Results": final-step exact match of every run, as tables.

"After sweeping across variations of training data [...] we find that the minimal structures and architecture
required for 'downward generalization' are 4 layer 2 head GPT-2 architecture models trained on {(0,0), (0,2),
(1,2), (2,1), (2,2)}. [...] we choose the single seed with the best performing final-checkpoint." The sweep
is 50 runs: the five mixtures of ``grammar.constructions.SWEEP_MIXTURES``, the two architectures of
``model.ARCHITECTURES`` and the five seeds of ``config.SEEDS``.

The unit of this module is one row per (run, evaluation set, offset) at the last step of the run
(:data:`SWEEP_COLUMNS`), made from a run's ``metrics.csv`` by :func:`final_step_rows`. The score of a run on a
split is its exact match on ``dev`` or on the ``_report`` half of a held-out split, averaged over the three
offsets (:func:`run_scores`). The tables are the mean over seeds per mixture and architecture, the runs of
the paper's mixture seed by seed, and the seed with the highest mean over the held-out constructions
(:func:`sweep_report`, the text of ``results/sweep/sweep.md``; :func:`per_run_rows`, the rows of ``per_run.csv``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

from grammar.constructions import (
    DEPTH3_SPLITS, INTRANSITIVE_CONSTRUCTIONS, PAPER_MIXTURE, SWEEP_MIXTURES, TRANSITIVE_CONSTRUCTIONS, Construction,
    construction_label, mixture_name, split_name, split_order,
)
from training.config import TOTAL_STEPS
from training.evaluation import POOLED_COLUMNS, markdown_table, mean_over_offsets, pool_frames, read_rows, split_label
from training.model import PAPER_ARCHITECTURE

SWEEP_COLUMNS: tuple[str, ...] = ("mixture", "architecture", "seed", "step", *POOLED_COLUMNS)
"""Columns of ``final_step_metrics.csv``: the run (mixture name, architecture, seed), the step of its last
evaluation, then ``evaluation.POOLED_COLUMNS``: the evaluation set, the position offset, the number of sentences,
the fraction translated exactly and the mean fraction of head-final tokens predicted correctly."""

Run: TypeAlias = tuple[str, str, int]
"""A run of the sweep: (mixture name, architecture name, seed)."""

TABLE_SPLITS: tuple[str, ...] = (
    "dev", *(split_name(c) for c in TRANSITIVE_CONSTRUCTIONS), split_name(INTRANSITIVE_CONSTRUCTIONS[1]), *DEPTH3_SPLITS,
)
"""Columns of the table over all mixtures: ``dev``, the nine transitive constructions (0,0) to (2,2), the
held-out intransitive construction, and the three depth-3 splits of the "(2,2) to (3,2)" structure
generalization test. A construction is trained in some mixtures and held out in others."""

PER_RUN_COLUMNS: tuple[str, ...] = ("mixture", "architecture", "seed", *TABLE_SPLITS, "held_out_mean")
"""Columns of ``per_run.csv``: the run, its exact match on every split of :data:`TABLE_SPLITS` (empty where the
mixture trains on the construction) and its mean over the held-out transitive constructions."""


def final_step_rows(metrics: Sequence[Mapping[str, str]]) -> list[dict[str, object]]:
    """The last evaluation of a run, pooled over frames: one row per evaluation set and offset.

    Parameters
    ----------
    metrics : Sequence[Mapping[str, str]]
        The rows of a run's ``metrics.csv`` (``train.METRICS_COLUMNS``).

    Returns
    -------
    list[dict[str, object]]
        Keys ``step`` and ``evaluation.POOLED_COLUMNS``, in the order of the file (``evaluation.pool_frames`` of
        the rows of the last step).

    Examples
    --------
    >>> metrics = [
    ...     {"step": "5", "subset": "dev", "frame_id": "F001", "offset": "0", "n": "2", "exact_match": "0.0", "token_accuracy": "0.5"},
    ...     {"step": "10", "subset": "dev", "frame_id": "F001", "offset": "0", "n": "1", "exact_match": "1.0", "token_accuracy": "1.0"},
    ...     {"step": "10", "subset": "dev", "frame_id": "F002", "offset": "0", "n": "3", "exact_match": "0.0", "token_accuracy": "0.5"}]
    >>> final_step_rows(metrics)
    [{'step': 10, 'subset': 'dev', 'offset': 0, 'n': 4, 'exact_match': 0.25, 'token_accuracy': 0.625}]
    """
    last = max(int(row["step"]) for row in metrics)
    return [{"step": last, **row} for row in pool_frames([row for row in metrics if int(row["step"]) == last])]


def collect_runs(runs_dir: Path) -> list[dict[str, object]]:
    """The final-step rows of every finished run under a folder of training runs.

    Parameters
    ----------
    runs_dir : Path
        Laid out as ``run_train.py`` writes it: ``<mixture name>/<architecture>-s<seed>/metrics.csv``.

    Returns
    -------
    list[dict[str, object]]
        Keys :data:`SWEEP_COLUMNS`; runs sorted by mixture (in the order of ``SWEEP_MIXTURES``), architecture
        and seed. A run whose last evaluation is not at step ``TOTAL_STEPS`` is left out.

    Examples
    --------
    >>> import tempfile
    >>> from training.evaluation import write_rows
    >>> metrics = [{"step": 75_000, "subset": "dev", "frame_id": "F001", "offset": 0, "n": 2, "exact_match": 1.0, "token_accuracy": 1.0}]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _ = write_rows(Path(tmp) / "00_22" / "gpt2-4l2h256d-s42" / "metrics.csv", metrics, tuple(metrics[0]))
    ...     collect_runs(Path(tmp))  # doctest: +NORMALIZE_WHITESPACE
    [{'mixture': '00_22', 'architecture': 'gpt2-4l2h256d', 'seed': 42, 'step': 75000, 'subset': 'dev', 'offset': 0,
      'n': 2, 'exact_match': 1.0, 'token_accuracy': 1.0}]
    """
    runs: list[tuple[int, str, int, Path]] = []
    for path in runs_dir.glob("*/*-s*/metrics.csv"):
        architecture, seed = path.parent.name.rsplit("-s", 1)
        runs.append((list(SWEEP_MIXTURES).index(path.parent.parent.name), architecture, int(seed), path))
    rows: list[dict[str, object]] = []
    for mixture_index, architecture, seed, path in sorted(runs):
        final = final_step_rows(read_rows(path))
        if final[0]["step"] == TOTAL_STEPS:
            run = {"mixture": list(SWEEP_MIXTURES)[mixture_index], "architecture": architecture, "seed": seed}
            rows.extend({**run, **row} for row in final)
    return rows


def run_scores(rows: Sequence[Mapping[str, object]]) -> dict[Run, dict[str, float]]:
    """The score of every run on every evaluation split: exact match averaged over the offsets.

    Parameters
    ----------
    rows : Sequence[Mapping[str, object]]
        Final-step rows (:data:`SWEEP_COLUMNS`; values may be strings).

    Returns
    -------
    dict[Run, dict[str, float]]
        Run -> split -> exact match in [0, 1]. ``dev`` is scored on ``dev``, every held-out split on its
        ``_report`` half; the ``_select`` halves are not used.

    Examples
    --------
    >>> run = {"mixture": "00_22", "architecture": "gpt2-4l2h256d", "seed": 42}
    >>> rows = [{**run, "subset": "subj1_obj0_report", "offset": 0, "exact_match": "1.0"},
    ...         {**run, "subset": "subj1_obj0_report", "offset": 50, "exact_match": "0.5"},
    ...         {**run, "subset": "subj1_obj0_select", "offset": 0, "exact_match": "0.0"}]
    >>> run_scores(rows)
    {('00_22', 'gpt2-4l2h256d', 42): {'subj1_obj0': 0.75}}
    """
    by_offset: dict[Run, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        subset = str(row["subset"])
        if subset == "dev" or subset.endswith("_report"):
            run = (str(row["mixture"]), str(row["architecture"]), int(row["seed"]))
            by_offset[run][subset.removesuffix("_report")][int(row["offset"])] = float(row["exact_match"])
    return {run: {split: mean_over_offsets(values) for split, values in splits.items()} for run, splits in by_offset.items()}


def held_out_constructions(mixture: frozenset[Construction]) -> tuple[Construction, ...]:
    """The transitive constructions (0,0) to (2,2) that a training mixture holds out.

    Parameters
    ----------
    mixture : frozenset[Construction]

    Returns
    -------
    tuple[Construction, ...]
        For the paper's mixture the four "out of distribution constructions" of Sec 3.2.

    Examples
    --------
    >>> held_out_constructions(PAPER_MIXTURE)
    ((0, 1), (1, 0), (1, 1), (2, 0))
    """
    return tuple(c for c in TRANSITIVE_CONSTRUCTIONS if c not in mixture)


def held_out_mean(score: Mapping[str, float], mixture: frozenset[Construction]) -> float:
    """Mean exact match of one run over the held-out transitive constructions of its mixture, each weighted equally.

    Parameters
    ----------
    score : Mapping[str, float]
        Split -> exact match of the run (one entry of :func:`run_scores`).
    mixture : frozenset[Construction]

    Returns
    -------
    float

    Examples
    --------
    >>> held_out_mean({"subj0_obj1": 1.0, "subj1_obj0": 0.5, "subj1_obj1": 1.0, "subj2_obj0": 0.5, "dev": 1.0}, PAPER_MIXTURE)
    0.75
    """
    values = [score[split_name(c)] for c in held_out_constructions(mixture)]
    return sum(values) / len(values)


def best_seed(scores: Mapping[Run, Mapping[str, float]], mixture: str, architecture: str) -> int:
    """The seed whose final checkpoint has the highest mean over the held-out constructions.

    Parameters
    ----------
    scores : Mapping[Run, Mapping[str, float]]
        From :func:`run_scores`.
    mixture : str
        Mixture name.
    architecture : str

    Returns
    -------
    int

    Examples
    --------
    >>> low = {"subj0_obj1": 0.5, "subj1_obj0": 0.5, "subj1_obj1": 0.5, "subj2_obj0": 0.5}
    >>> high = {**low, "subj2_obj0": 0.9}
    >>> best_seed({("00_02_12_21_22", "gpt2-4l2h256d", 42): high, ("00_02_12_21_22", "gpt2-4l2h256d", 43): low},
    ...           "00_02_12_21_22", "gpt2-4l2h256d")
    42
    """
    means = {seed: held_out_mean(score, SWEEP_MIXTURES[mixture]) for (m, a, seed), score in scores.items()
             if (m, a) == (mixture, architecture)}
    return max(means, key=means.get)


def mixture_label(mixture: str) -> str:
    """A training mixture as the paper writes it: its set of constructions.

    Parameters
    ----------
    mixture : str
        Mixture name.

    Returns
    -------
    str

    Examples
    --------
    >>> mixture_label("00_02_12_21_22")
    '{(0,0), (0,2), (1,2), (2,1), (2,2)}'
    """
    return "{" + ", ".join(construction_label(c) for c in sorted(SWEEP_MIXTURES[mixture])) + "}"


def mean_over_seeds_table(scores: Mapping[Run, Mapping[str, float]]) -> str:
    """Final-step exact match per mixture and architecture, mean over seeds, in percent.

    Parameters
    ----------
    scores : Mapping[Run, Mapping[str, float]]

    Returns
    -------
    str
        A Markdown table with one row per (mixture, architecture) and one column per split of
        :data:`TABLE_SPLITS`; a construction the mixture trains on reads ``trained``.

    Examples
    --------
    >>> score = {"dev": 1.0, "subj0_obj1": 0.5, "subj1_obj0": 0.25}
    >>> table = mean_over_seeds_table({("00_02_12_21_22", "gpt2-4l2h256d", 42): score,
    ...                                ("00_02_12_21_22", "gpt2-4l2h256d", 43): {**score, "subj0_obj1": 1.0}})
    >>> print(table.splitlines()[0][:77])
    | Training mixture | Architecture | Seeds | training frames | (0,0) | (0,1) |
    >>> print(table.splitlines()[2][:101])
    | {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 2 | 100.0 | trained | 75.0 | trained | 25.0 |
    """
    groups: dict[tuple[str, str], list[Mapping[str, float]]] = defaultdict(list)
    for (mixture, architecture, _), score in scores.items():
        groups[mixture, architecture].append(score)
    trained = {name: {split_name(c) for c in mixture} for name, mixture in SWEEP_MIXTURES.items()}
    body = []
    for (mixture, architecture), group in groups.items():
        cells = [mixture_label(mixture), architecture, str(len(group))]
        for split in TABLE_SPLITS:
            values = [score[split] for score in group if split in score]
            cells.append("trained" if split in trained[mixture] else f"{100 * sum(values) / len(values):.1f}" if values else "")
        body.append(cells)
    return markdown_table(["Training mixture", "Architecture", "Seeds", *(split_label(split) for split in TABLE_SPLITS)], body)


def per_seed_table(scores: Mapping[Run, Mapping[str, float]], mixture: frozenset[Construction] = PAPER_MIXTURE) -> str:
    """Final-step exact match of every run of one mixture, in percent, with the mean and minimum over its held-out constructions.

    Parameters
    ----------
    scores : Mapping[Run, Mapping[str, float]]
    mixture : frozenset[Construction]
        Default the paper's.

    Returns
    -------
    str
        A Markdown table with one row per (architecture, seed); the columns are the evaluation splits of the
        mixture in the grammar's order.

    Examples
    --------
    >>> score = {"dev": 1.0, "subj1_obj1": 0.9997, "subj0_obj1": 0.9574, "subj1_obj0": 0.9997, "subj2_obj0": 0.9548}
    >>> table = per_seed_table({("00_02_12_21_22", "gpt2-4l2h256d", 42): score})
    >>> print(table.splitlines()[0])
    | Architecture | Seed | training frames | (1,1) | (0,1) | (1,0) | (2,0) | Held-out mean | Held-out minimum |
    >>> print(table.splitlines()[2])
    | gpt2-4l2h256d | 42 | 100.00 | 99.97 | 95.74 | 99.97 | 95.48 | 97.79 | 95.48 |
    """
    name = mixture_name(mixture)
    runs = {run: score for run, score in scores.items() if run[0] == name}
    splits = [split for split in ("dev", *split_order(mixture)[1:]) if any(split in score for score in runs.values())]
    held_out = [split_name(c) for c in held_out_constructions(mixture)]
    body = []
    for (_, architecture, seed), score in runs.items():
        cells = [architecture, str(seed), *(f"{100 * score[split]:.2f}" for split in splits)]
        body.append([*cells, f"{100 * held_out_mean(score, mixture):.2f}", f"{100 * min(score[split] for split in held_out):.2f}"])
    return markdown_table(["Architecture", "Seed", *(split_label(split) for split in splits), "Held-out mean", "Held-out minimum"], body)


def best_seed_table(scores: Mapping[Run, Mapping[str, float]]) -> str:
    """Mean exact match over the held-out constructions of every run, in percent, and the best seed per mixture and architecture.

    Parameters
    ----------
    scores : Mapping[Run, Mapping[str, float]]

    Returns
    -------
    str
        A Markdown table with one row per (mixture, architecture) and one column per seed.

    Examples
    --------
    >>> low = {"subj0_obj1": 0.5, "subj1_obj0": 0.5, "subj1_obj1": 0.5, "subj2_obj0": 0.5}
    >>> table = best_seed_table({("00_02_12_21_22", "gpt2-4l2h256d", 42): {**low, "subj2_obj0": 0.9},
    ...                          ("00_02_12_21_22", "gpt2-4l2h256d", 43): low})
    >>> print(table)
    | Training mixture | Architecture | Seed 42 | Seed 43 | Best seed |
    |---|---|---|---|---|
    | {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 60.00 | 50.00 | 42 |
    """
    seeds = sorted({seed for _, _, seed in scores})
    groups = list(dict.fromkeys((mixture, architecture) for mixture, architecture, _ in scores))
    body = []
    for mixture, architecture in groups:
        cells = [f"{100 * held_out_mean(scores[mixture, architecture, seed], SWEEP_MIXTURES[mixture]):.2f}"
                 if (mixture, architecture, seed) in scores else "" for seed in seeds]
        body.append([mixture_label(mixture), architecture, *cells, str(best_seed(scores, mixture, architecture))])
    return markdown_table(["Training mixture", "Architecture", *(f"Seed {seed}" for seed in seeds), "Best seed"], body)


def per_run_rows(scores: Mapping[Run, Mapping[str, float]]) -> list[dict[str, object]]:
    """One row per run for ``per_run.csv``: its exact match on every split of the sweep tables, and its held-out mean.

    Parameters
    ----------
    scores : Mapping[Run, Mapping[str, float]]
        From :func:`run_scores`.

    Returns
    -------
    list[dict[str, object]]
        Keys :data:`PER_RUN_COLUMNS`; a split the mixture trains on is empty; rates in [0, 1].

    Examples
    --------
    >>> score = {"dev": 1.0, "subj0_obj1": 0.5, "subj1_obj0": 0.5, "subj1_obj1": 1.0, "subj2_obj0": 1.0}
    >>> row = per_run_rows({("00_02_12_21_22", "gpt2-4l2h256d", 42): score})[0]
    >>> row["seed"], row["dev"], row["subj0_obj0"], row["subj0_obj1"], row["held_out_mean"]
    (42, 1.0, '', 0.5, 0.75)
    """
    return [
        {"mixture": mixture, "architecture": architecture, "seed": seed,
         **{split: score.get(split, "") for split in TABLE_SPLITS},
         "held_out_mean": held_out_mean(score, SWEEP_MIXTURES[mixture])}
        for (mixture, architecture, seed), score in scores.items()
    ]


def sweep_report(rows: Sequence[Mapping[str, object]]) -> str:
    """The text of ``sweep.md``: the three tables of the sweep and the seed with the best final checkpoint.

    Parameters
    ----------
    rows : Sequence[Mapping[str, object]]
        Final-step rows (:data:`SWEEP_COLUMNS`; values may be strings).

    Returns
    -------
    str
        The last sentence, which names the best seed of the paper's mixture and architecture, is left out when
        the rows hold no such run.

    Examples
    --------
    >>> run = {"mixture": "00_02_12_21_22", "architecture": "gpt2-4l2h256d", "seed": 42, "step": 75_000}
    >>> rows = [{**run, "subset": f"{split}_report", "offset": 0, "exact_match": 0.5}
    ...         for split in ("subj0_obj1", "subj1_obj0", "subj1_obj1", "subj2_obj0")]
    >>> text = sweep_report(rows).splitlines()
    >>> text[0], text[2][:26], text[-1]  # doctest: +NORMALIZE_WHITESPACE
    ('# Sweep of Sec 3.2: exact match after the last training step', '1 runs, last step 75000. T',
     "Seed with the highest held-out mean for the paper's mixture and architecture (gpt2-4l2h256d): 42.")
    """
    scores = run_scores(rows)
    paper = mixture_name(PAPER_MIXTURE)
    steps = sorted({int(row["step"]) for row in rows})
    best = []
    if any((mixture, architecture) == (paper, PAPER_ARCHITECTURE.name) for mixture, architecture, _ in scores):
        best = [f"Seed with the highest held-out mean for the paper's mixture and architecture ({PAPER_ARCHITECTURE.name}): "
                f"{best_seed(scores, paper, PAPER_ARCHITECTURE.name)}.", ""]
    return "\n".join([
        "# Sweep of Sec 3.2: exact match after the last training step",
        "",
        f"{len(scores)} runs, last step {', '.join(str(step) for step in steps)}. Teacher-forced exact match in percent, mean over the position",
        "offsets 0, 50 and 99; `training frames` is the `dev` set, every held-out split is scored on its `_report` half.",
        "Written by `src/training/run_results.py` from `final_step_metrics.csv`.",
        "",
        "## Mean over seeds, per training mixture and architecture",
        "",
        mean_over_seeds_table(scores),
        "",
        f"## Every run of the paper's mixture, {paper}",
        "",
        "Held-out mean and minimum are over the held-out constructions (0,1), (1,0), (1,1) and (2,0).",
        "",
        per_seed_table(scores),
        "",
        "## Mean over the held-out constructions, per seed",
        "",
        "Mean over the transitive constructions the mixture holds out, each weighted equally.",
        "",
        best_seed_table(scores),
        "",
        *best,
    ])
