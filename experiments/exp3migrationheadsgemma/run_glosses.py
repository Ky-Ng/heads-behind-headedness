"""Print MeCab morpheme glosses of the stored Japanese translations of Table 5, for reading by hand (Sec 6). CPU.

    uv sync --extra japanese
    uv run python experiments/exp3migrationheadsgemma/run_glosses.py
    uv run python experiments/exp3migrationheadsgemma/run_glosses.py --per-construction 10
    uv run python experiments/exp3migrationheadsgemma/run_glosses.py --ids japanese-10-020 japanese-00-018

Sec 6 says the translations were evaluated by an LLM judge "and manually reviewing a subset of glosses parsed from
the morphological analyzer (Kudo et al., 2004)", i.e. MeCab.

This script is a reconstruction. The script that produced the glosses for that review was not kept, no gloss file
was stored, and which translations were reviewed is not recorded. What is here is the authors' MeCab wrapper from
another project (MeCab through ``fugashi`` with the UniDic dictionary ``unidic-lite``), applied to
``results/table5/translations_japanese.csv``. It prints, per translation, the English sentence, the expected
head-final structure, the translation, and one line per morpheme: surface form, dictionary form, part of speech and
inflection form. By default it prints the first three translations of each construction. Its output is not an
input of Table 5. Korean has no analyzer here.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from experiments.exp3migrationheadsgemma.config import CONSTRUCTIONS, TABLE5, UNIDIC_PART_OF_SPEECH
from experiments.exp3migrationheadsgemma.judging import expected_structure
from experiments.exp3migrationheadsgemma.translation import read_rows, sentence_of, translations_path

try:
    import fugashi
except ImportError:  # the optional extra "japanese" is not installed
    fugashi = None


@dataclass(frozen=True)
class Morpheme:
    """One word of an analyzed sentence.

    Parameters
    ----------
    surface : str
        The word as written in the sentence, e.g. ``"追いかけ"``.
    lemma : str
        The analyzer's dictionary form, the same for every spelling and inflection of a word, e.g. ``"追い掛ける"``.
    pos : str
        Part of speech, e.g. ``"動詞"`` (verb), ``"名詞"`` (noun), ``"助詞"`` (particle).
    pos2 : str
        Subtype, e.g. ``"格助詞"`` (case particle).
    conj_form : str
        Inflection form of a verb or adjective, e.g. ``"連体形-一般"`` (the form used before a noun, as in a
        relative clause); empty for words that do not inflect.

    Examples
    --------
    >>> import pytest
    >>> _ = pytest.importorskip("fugashi")
    >>> analyse("猫を追いかけます")[2]
    Morpheme(surface='追いかけ', lemma='追い掛ける', pos='動詞', pos2='一般', conj_form='連用形-一般')
    """

    surface: str
    lemma: str
    pos: str
    pos2: str
    conj_form: str


@lru_cache(maxsize=1)
def _tagger() -> fugashi.Tagger:
    """Return the analyzer, created once.

    Returns
    -------
    fugashi.Tagger

    Raises
    ------
    SystemExit
        When ``fugashi`` is not installed.

    Examples
    --------
    >>> import pytest
    >>> _ = pytest.importorskip("fugashi")
    >>> _tagger() is _tagger()
    True
    """
    if fugashi is None:
        raise SystemExit("fugashi and unidic-lite are not installed; run `uv sync --extra japanese`")
    return fugashi.Tagger()


def analyse(text: str) -> list[Morpheme]:
    """Cut a Japanese string into words with dictionary forms and parts of speech.

    Parameters
    ----------
    text : str
        Japanese text.

    Returns
    -------
    list[Morpheme]
        In sentence order. A word the dictionary does not know keeps its surface as lemma.

    Examples
    --------
    >>> import pytest
    >>> _ = pytest.importorskip("fugashi")
    >>> [(m.surface, m.lemma, m.pos) for m in analyse("牛が狐を追いかける。")]
    [('牛', '牛', '名詞'), ('が', 'が', '助詞'), ('狐', '狐', '名詞'), ('を', 'を', '助詞'), ('追いかける', '追い掛ける', '動詞'), ('。', '。', '補助記号')]
    """
    morphemes = []
    for word in _tagger()(text):
        feature = word.feature
        conj_form = getattr(feature, "cForm", None)
        morphemes.append(Morpheme(
            surface=word.surface,
            lemma=getattr(feature, "lemma", None) or word.surface,
            pos=feature.pos1,
            pos2=feature.pos2,
            conj_form="" if conj_form in (None, "*") else conj_form,
        ))
    return morphemes


def japanese_part(translation: str) -> str:
    """A translation without the romanised reading Gemma sometimes appends in brackets or on a second line.

    Parameters
    ----------
    translation : str

    Returns
    -------
    str

    Examples
    --------
    >>> japanese_part("虎が蛇をつかむ (Tora ga hebi o tsukamu)"), japanese_part("狼は犬を追いかける。\\n(Ōkami wa ...)")
    ('虎が蛇をつかむ', '狼は犬を追いかける。')
    """
    return translation.split("\n")[0].split(" (")[0].strip()


def gloss(row: dict[str, str]) -> str:
    """The printed block of one translation: sentence, expected structure, translation, one line per morpheme.

    Parameters
    ----------
    row : dict[str, str]
        A row of ``translations_japanese.csv``.

    Returns
    -------
    str

    Examples
    --------
    >>> import pytest
    >>> _ = pytest.importorskip("fugashi")
    >>> row = {"id": "japanese-00-001", "subject_degree": "0", "object_degree": "0", "frame": "subject_bare__object_bare",
    ...        "nouns": "cow fox", "verbs": "chases", "english": "the cow chases the fox", "translation": "牛が狐を追いかける。"}
    >>> print(gloss(row))
    japanese-00-001  (0, 0)
      english      the cow chases the fox
      expected     cow-SUBJ fox-OBJ chases
      translation  牛が狐を追いかける。
        牛  牛  noun  普通名詞
        が  が  particle  格助詞
        狐  狐  noun  普通名詞
        を  を  particle  格助詞
        追いかける  追い掛ける  verb  一般  終止形-一般
        。  。  punctuation  句点
    """
    lines = [f"{row['id']}  ({row['subject_degree']}, {row['object_degree']})",
             f"  english      {row['english']}",
             f"  expected     {expected_structure(sentence_of(row))}",
             f"  translation  {row['translation']}"]
    for m in analyse(japanese_part(row["translation"])):
        lines.append("    " + "  ".join(part for part in (m.surface, m.lemma, UNIDIC_PART_OF_SPEECH.get(m.pos, m.pos), m.pos2, m.conj_form)
                                        if part))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Print the glosses of the chosen stored Japanese translations.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main(["--ids", "japanese-00-001"])  # doctest: +SKIP
    japanese-00-001  (0, 0)
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-construction", type=int, default=3, metavar="N",
                        help="print the first N translations of each construction (default: 3)")
    parser.add_argument("--ids", nargs="+", default=None, help="print these translation ids instead")
    args = parser.parse_args(argv)
    rows = read_rows(translations_path(TABLE5, "japanese"))
    if args.ids is not None:
        chosen = [row for row in rows if row["id"] in args.ids]
    else:
        chosen = [row for construction in CONSTRUCTIONS
                  for row in [r for r in rows if (int(r["subject_degree"]), int(r["object_degree"])) == construction][:args.per_construction]]
    print("\n\n".join(gloss(row) for row in chosen))


if __name__ == "__main__":
    main()
