"""Gemma's greedy translations of the construction sentences: the raw material of Table 5 (Sec 6, App. B.2).

Behaviour only, no patching: the answer prefix of App. B.1 is empty and the model writes until ``<end_of_turn>`` or
the token limit. Import-only; ``run_translate.py`` is the command.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.exp3migrationheadsgemma.config import CONSTRUCTIONS, SEED, TRANSLATION_MAX_NEW_TOKENS
from experiments.exp3migrationheadsgemma.constructions import FrameSentence, construction_frames, construction_sentences
from experiments.exp3migrationheadsgemma.prompting import encode, greedy_answer
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES

if TYPE_CHECKING:
    from torch import nn
    from transformers import PreTrainedTokenizerBase


def translations_path(folder: Path, key: str) -> Path:
    """Where one language's translations are stored.

    Parameters
    ----------
    folder : Path
        ``config.TABLE5``, or its counterpart under ``config.SMOKE``.
    key : str
        Key of ``stimuli.LANGUAGES``.

    Returns
    -------
    Path

    Examples
    --------
    >>> translations_path(Path("results/table5"), "korean").as_posix()
    'results/table5/translations_korean.csv'
    """
    return folder / f"translations_{key}.csv"


def source_rows(key: str, n: int) -> list[dict[str, str]]:
    """The sentences to translate for one language: ``n`` per construction, without their translations.

    Parameters
    ----------
    key : str
        Key of ``stimuli.LANGUAGES``.
    n : int
        Sentences per construction (``config.N_PER_CONSTRUCTION``).

    Returns
    -------
    list[dict[str, str]]
        One row per sentence with every column of ``config.TRANSLATION_FIELDS`` except ``translation`` and
        ``finished``. The id is ``<language>-<s><o>-<index>``.

    Examples
    --------
    >>> rows = source_rows("japanese", 2)
    >>> len(rows), rows[0]["id"], rows[0]["english"], rows[2]["id"], rows[2]["frame"]
    (18, 'japanese-00-000', 'the tiger grabs the snake', 'japanese-01-000', 'subject_bare__object_subject_gap')
    >>> rows[0]["nouns"], rows[0]["verbs"], rows[0]["subject_degree"], rows[0]["object_degree"]
    ('tiger snake', 'grabs', '0', '0')
    """
    rows = []
    for construction in CONSTRUCTIONS:
        for index, sentence in enumerate(construction_sentences(LANGUAGES[key], construction, n, SEED)):
            rows.append({"id": f"{key}-{construction[0]}{construction[1]}-{index:03d}", "language": key,
                         "subject_degree": str(construction[0]), "object_degree": str(construction[1]),
                         "frame": sentence.frame.name, "nouns": " ".join(sentence.nouns), "verbs": " ".join(sentence.verbs),
                         "english": sentence.english})
    return rows


def sentence_of(row: dict[str, str]) -> FrameSentence:
    """Rebuild the sentence of a translation row.

    Parameters
    ----------
    row : dict[str, str]
        A row with the columns ``subject_degree``, ``object_degree``, ``frame``, ``nouns`` and ``verbs``.

    Returns
    -------
    FrameSentence

    Examples
    --------
    >>> row = {"subject_degree": "1", "object_degree": "0", "frame": "subject_object_gap__object_bare",
    ...        "nouns": "horse monkey bee", "verbs": "grabs observes"}
    >>> sentence_of(row).english
    'the horse that the monkey grabs observes the bee'
    """
    frames = {frame.name: frame for frame in construction_frames((int(row["subject_degree"]), int(row["object_degree"])))}
    return FrameSentence(frames[row["frame"]], tuple(row["nouns"].split()), tuple(row["verbs"].split()))


def translate(model: nn.Module, tokenizer: PreTrainedTokenizerBase, key: str, n: int) -> list[dict[str, str]]:
    """Gemma's greedy translation of ``n`` sentences of every construction.

    Parameters
    ----------
    model : nn.Module
        Gemma (``prompting.load_model``).
    tokenizer : PreTrainedTokenizerBase
        Its tokenizer.
    key : str
        Key of ``stimuli.LANGUAGES``.
    n : int
        Sentences per construction.

    Returns
    -------
    list[dict[str, str]]
        The rows of :func:`source_rows` with ``translation`` (decoded, stripped) and ``finished`` (``"1"`` when
        Gemma ended its turn within ``config.TRANSLATION_MAX_NEW_TOKENS`` tokens, else ``"0"``).

    Examples
    --------
    >>> rows = translate(model, tokenizer, "japanese", 50)  # doctest: +SKIP
    >>> rows[1]["english"], rows[1]["translation"], rows[1]["finished"]  # doctest: +SKIP
    ('the cow chases the fox', '牛が狐を追いかける。', '1')
    """
    rows = source_rows(key, n)
    for row in rows:
        ids = encode(tokenizer, LANGUAGES[key], sentence_of(row))[0]
        answer = greedy_answer(model, tokenizer, ids, TRANSLATION_MAX_NEW_TOKENS)
        row["translation"] = tokenizer.decode(answer).strip()
        row["finished"] = str(int(len(answer) < TRANSLATION_MAX_NEW_TOKENS))
        if row["id"].endswith(f"-{n - 1:03d}"):  # one line of progress per construction
            print(f"{row['id']}: {row['english']} → {row['translation']}", flush=True)
    return rows


def write_rows(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    """Write rows as CSV (UTF-8, header first).

    Parameters
    ----------
    path : Path
        Missing parent folders are created.
    fields : tuple[str, ...]
        Column names, in order.
    rows : list[dict[str, str]]

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     target = Path(tmp) / "sub" / "rows.csv"
    ...     write_rows(target, ("id", "translation"), [{"id": "a", "translation": "犬は、猫を見る。"}])
    ...     read_rows(target)
    [{'id': 'a', 'translation': '犬は、猫を見る。'}]
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV written by :func:`write_rows`.

    Parameters
    ----------
    path : Path

    Returns
    -------
    list[dict[str, str]]

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.config import TABLE5
    >>> rows = read_rows(translations_path(TABLE5, "japanese"))
    >>> len(rows), rows[0]["id"], rows[1]["translation"]
    (450, 'japanese-00-000', '牛が狐を追いかける。')
    """
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
