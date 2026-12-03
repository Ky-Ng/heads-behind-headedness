"""Judge batches and judge verdicts of Table 5 (Sec 6: "We evaluate translations using LLM as judge").

The judging itself is not code. Two judges each read every translation in shuffled batches, without its
construction, next to the expected head-final structure, following ``results/table5/judge/judge_instructions.md``,
and wrote one verdict file per batch. This module writes the batches (:func:`batch_rows`, :func:`write_batches`),
checks that the batches on disk are the ones that were judged (:func:`batches_not_judged`) and reads the stored
verdicts (:func:`load_verdicts`). A verdict names the *kind* of the translation's structure and says whether its
words are right:

- Same Syntax: the kind is ``same``.
- Correct Translation: Same Syntax, and every noun and verb is a correct translation in its place.

``verdicts_adjudicated.csv`` settles the rows where the two judges give different scores, and a few rows where one
ruling on a word is applied uniformly; each of its rows carries the reason. Import-only.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import NamedTuple

from experiments.exp3migrationheadsgemma.config import BATCH_FIELDS, BATCH_SIZE, JUDGED_BATCH_SHA256, JUDGES, KINDS, VERDICT_FIELDS
from experiments.exp3migrationheadsgemma.constructions import FrameSentence
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES
from experiments.exp3migrationheadsgemma.translation import read_rows, sentence_of, write_rows


def expected_structure(sentence: FrameSentence) -> str:
    """The head-final rendering of a sentence in English words, each clause in brackets before its head noun.

    Parameters
    ----------
    sentence : FrameSentence

    Returns
    -------
    str
        Nouns carry ``-SUBJ`` or ``-OBJ`` (their role in their own clause); the last word is the main verb. Inside a
        bracket stands the one noun the clause states, so ``[X-SUBJ verb]`` is an object-gap clause on the next noun.

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.constructions import build_frame
    >>> expected_structure(FrameSentence(build_frame((), ("object_gap",)), ("tiger", "snake", "deer"), ("mocks", "chases")))
    'tiger-SUBJ [deer-SUBJ chases] snake-OBJ mocks'
    >>> frame = build_frame(("subject_gap", "object_gap"), ())  # the n1 that v1 the n2 that the n3 v2 v3 the n4
    >>> expected_structure(FrameSentence(frame, ("dog", "cat", "bird", "cow"), ("sees", "bites", "lifts")))
    '[[bird-SUBJ bites] cat-OBJ sees] dog-SUBJ cow-OBJ lifts'
    """
    units: list[str] = []
    clause = ""  # the clause waiting for its head noun, which is the next word
    for index, (slot, role) in enumerate(sentence.frame.head_final):
        word = sentence.word(slot)
        if role:
            units.append(f"{clause}{word}-{'OBJ' if role == 'object' else 'SUBJ'}")
            clause = ""
        elif index < len(sentence.frame.head_final) - 1:
            clause = f"[{units.pop()} {word}] "  # a clause states one noun: the phrase just before its verb
        else:
            units.append(word)
    return " ".join(units)


def batch_rows(rows: list[dict[str, str]], seed: int) -> list[list[dict[str, str]]]:
    """Shuffle the translations of both languages together and cut them into batches for the judges.

    Parameters
    ----------
    rows : list[dict[str, str]]
        Translation rows (``config.TRANSLATION_FIELDS``), Japanese first, then Korean.
    seed : int
        Seed of the shuffle (``config.SEED``).

    Returns
    -------
    list[list[dict[str, str]]]
        Batches of ``config.BATCH_SIZE`` rows with the columns ``config.BATCH_FIELDS``: the construction is left out
        and the expected structure (:func:`expected_structure`) is added.

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.translation import source_rows
    >>> rows = [dict(row, translation="") for key in LANGUAGES for row in source_rows(key, 5)]
    >>> batches = batch_rows(rows, 0)
    >>> [len(batch) for batch in batches], sorted(batches[0][0])
    ([75, 15], ['english', 'expected', 'id', 'target_language', 'translation'])
    """
    order = list(rows)
    random.Random(seed).shuffle(order)
    return [[{"id": row["id"], "target_language": LANGUAGES[row["language"]].name, "english": row["english"],
              "translation": row["translation"], "expected": expected_structure(sentence_of(row))}
             for row in order[start:start + BATCH_SIZE]]
            for start in range(0, len(order), BATCH_SIZE)]


def write_batches(folder: Path, batches: list[list[dict[str, str]]]) -> list[Path]:
    """Write the judge batches as ``batch_<k>.csv``.

    Parameters
    ----------
    folder : Path
    batches : list[list[dict[str, str]]]
        From :func:`batch_rows`.

    Returns
    -------
    list[Path]

    Examples
    --------
    >>> import tempfile
    >>> batch = [{"id": "japanese-00-000", "target_language": "Japanese", "english": "the dog chases the cat",
    ...           "translation": "犬が猫を追いかける。", "expected": "dog-SUBJ cat-OBJ chases"}]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     [path.name for path in write_batches(Path(tmp), [batch, batch])]
    ['batch_00.csv', 'batch_01.csv']
    """
    paths = [folder / f"batch_{index:02d}.csv" for index in range(len(batches))]
    for path, batch in zip(paths, batches):
        write_rows(path, BATCH_FIELDS, batch)
    return paths


def batches_not_judged(folder: Path) -> list[str]:
    """Judge batches under a folder that are not, byte for byte, the batches the stored verdicts were written for.

    A verdict file names translations by id only. The text a verdict is about is the row of that id in the batch the
    judge read, so the verdicts apply only as long as the batch files are those of ``config.JUDGED_BATCH_SHA256``.

    Parameters
    ----------
    folder : Path
        Holds ``batch_<k>.csv``.

    Returns
    -------
    list[str]
        Sorted names of the batch files whose sha256 differs from the recorded one, that are recorded but missing, or
        that are present but not recorded. Empty when the verdicts apply.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp3migrationheadsgemma.config import JUDGE
    >>> batches_not_judged(JUDGE)
    []
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     copy = Path(tmp)
    ...     for path in JUDGE.glob("batch_*.csv"):
    ...         _ = (copy / path.name).write_bytes(path.read_bytes() + (b"x" if path.name == "batch_03.csv" else b""))
    ...     (copy / "batch_11.csv").unlink()
    ...     batches_not_judged(copy)
    ['batch_03.csv', 'batch_11.csv']
    """
    found = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.glob("batch_*.csv")}
    return sorted(name for name in {*found, *JUDGED_BATCH_SHA256} if found.get(name) != JUDGED_BATCH_SHA256.get(name))


class Verdict(NamedTuple):
    """One reading of a translation: the kind of its structure and whether the words in it are right.

    Parameters
    ----------
    kind : str
        One of ``config.KINDS``.
    words_correct : bool
        Whether every noun and verb is a correct translation of the English word in its place.

    Examples
    --------
    >>> verdict = Verdict("same", False)
    >>> verdict.same_syntax, verdict.correct, Verdict("passive", True).correct
    (True, False, False)
    """

    kind: str
    words_correct: bool

    @property
    def same_syntax(self) -> bool:
        """Same Syntax: the expected structure, whatever words fill it.

        Returns
        -------
        bool

        Examples
        --------
        >>> Verdict("same", False).same_syntax, Verdict("gap_changed", True).same_syntax
        (True, False)
        """
        return self.kind == "same"

    @property
    def correct(self) -> bool:
        """Correct Translation: the expected structure with every noun and verb correctly translated in its place.

        Returns
        -------
        bool

        Examples
        --------
        >>> Verdict("same", True).correct, Verdict("same", False).correct, Verdict("scrambled", True).correct
        (True, False, False)
        """
        return self.same_syntax and self.words_correct

    @property
    def scores(self) -> tuple[bool, bool]:
        """The two scores of Table 5; the judges agree on a translation when these agree.

        Returns
        -------
        tuple[bool, bool]
            ``(same syntax, correct translation)``.

        Examples
        --------
        >>> Verdict("same", True).scores, Verdict("scrambled", True).scores
        ((True, True), (False, False))
        """
        return self.same_syntax, self.correct


def parse_verdict(row: dict[str, str]) -> Verdict:
    """A row of a verdict file (``config.VERDICT_FIELDS``) as a :class:`Verdict`.

    Parameters
    ----------
    row : dict[str, str]
        Exactly the columns of ``config.VERDICT_FIELDS``, a kind of ``config.KINDS`` and ``words_correct`` 0 or 1
        (asserted).

    Returns
    -------
    Verdict

    Examples
    --------
    >>> parse_verdict({"id": "korean-01-003", "kind": "gap_changed", "words_correct": "0", "reason": "object clause"})
    Verdict(kind='gap_changed', words_correct=False)
    """
    assert tuple(row) == VERDICT_FIELDS and row["kind"] in KINDS and row["words_correct"] in ("0", "1"), row
    return Verdict(row["kind"], row["words_correct"] == "1")


def read_verdicts(folder: Path, ids: list[str]) -> tuple[dict[str, dict[str, Verdict]], dict[str, Verdict]]:
    """Every judge's verdicts in a folder, and the adjudicated ones.

    Parameters
    ----------
    folder : Path
        Holds ``verdicts_<judge>_batch_<k>.csv`` for every judge of ``config.JUDGES`` and, optionally,
        ``verdicts_adjudicated.csv`` in the same columns.
    ids : list[str]
        Every translation id; each must have a verdict from every judge.

    Returns
    -------
    tuple[dict[str, dict[str, Verdict]], dict[str, Verdict]]
        ``by_judge[judge][id]`` and ``adjudicated[id]``.

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.config import JUDGE
    >>> by_judge, adjudicated = read_verdicts(JUDGE, ["japanese-00-012"])
    >>> sorted(by_judge), len(by_judge["a"]), len(adjudicated), adjudicated["japanese-00-012"]
    (['a', 'b'], 900, 14, Verdict(kind='same', words_correct=True))
    """
    by_judge: dict[str, dict[str, Verdict]] = {}
    for judge in JUDGES:
        by_judge[judge] = {row["id"]: parse_verdict(row) for path in sorted(folder.glob(f"verdicts_{judge}_batch_*.csv"))
                           for row in read_rows(path)}
        missing = [i for i in ids if i not in by_judge[judge]]
        assert not missing, f"judge {judge}: {len(missing)} translations without a verdict, e.g. {missing[:3]}"
    settled = folder / "verdicts_adjudicated.csv"
    return by_judge, ({row["id"]: parse_verdict(row) for row in read_rows(settled)} if settled.exists() else {})


def settle(ids: list[str], by_judge: dict[str, dict[str, Verdict]], adjudicated: dict[str, Verdict]) -> dict[str, Verdict]:
    """The final verdict per translation: the adjudicated one where it exists, else the first judge's.

    The judges must agree on the two scores (:attr:`Verdict.scores`) of every translation without an adjudicated
    verdict; they may name different kinds for a translation that neither calls ``same``.

    Parameters
    ----------
    ids : list[str]
    by_judge : dict[str, dict[str, Verdict]]
    adjudicated : dict[str, Verdict]

    Returns
    -------
    dict[str, Verdict]

    Examples
    --------
    >>> a = {"x": Verdict("same", True), "y": Verdict("same", True), "z": Verdict("passive", False)}
    >>> b = {"x": Verdict("same", True), "y": Verdict("same", False), "z": Verdict("other", False)}
    >>> settle(["x", "y", "z"], {"a": a, "b": b}, {"y": Verdict("same", False)})
    {'x': Verdict(kind='same', words_correct=True), 'y': Verdict(kind='same', words_correct=False), 'z': Verdict(kind='passive', words_correct=False)}
    """
    final = {}
    for i in ids:
        agree = len({by_judge[judge][i].scores for judge in JUDGES}) == 1
        assert agree or i in adjudicated, f"{i}: the judges disagree and no adjudicated verdict exists"
        final[i] = adjudicated[i] if i in adjudicated else by_judge[JUDGES[0]][i]
    return final


def load_verdicts(folder: Path, ids: list[str]) -> tuple[dict[str, Verdict], dict[str, dict[str, Verdict]]]:
    """The verdict of every translation, final and per judge.

    Parameters
    ----------
    folder : Path
        See :func:`read_verdicts`.
    ids : list[str]
        Every translation id.

    Returns
    -------
    tuple[dict[str, Verdict], dict[str, dict[str, Verdict]]]
        ``final[id]`` and ``by_judge[judge][id]``.

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.config import JUDGE
    >>> final, by_judge = load_verdicts(JUDGE, ["japanese-00-001", "japanese-00-018"])
    >>> final["japanese-00-001"], final["japanese-00-018"], by_judge["a"]["japanese-00-018"].scores == by_judge["b"]["japanese-00-018"].scores
    (Verdict(kind='same', words_correct=True), Verdict(kind='same', words_correct=False), False)
    """
    by_judge, adjudicated = read_verdicts(folder, ids)
    return settle(ids, by_judge, adjudicated), by_judge
