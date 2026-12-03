"""Tests of grammar/unused_words.py: the 53 vocabulary items that never occur in the data."""

from __future__ import annotations

import csv
from pathlib import Path

from grammar.unused_words import UNUSED_WORDS
from grammar.vocab import lexicon_words


def test_size_and_content() -> None:
    assert len(UNUSED_WORDS) == len(set(UNUSED_WORDS)) == 53
    assert UNUSED_WORDS[-1] == "that" and UNUSED_WORDS[:4] == ("assumes", "assume", "believes", "believe")
    assert len(UNUSED_WORDS[:-1]) == 52                 # two forms of each of 26 complement-taking verbs


def test_disjoint_from_table_3() -> None:
    assert not set(UNUSED_WORDS) & lexicon_words()


def test_never_generated(paper_dataset: Path) -> None:
    """Every word of every generated file is a word of Table 3, and every word of Table 3 occurs."""
    seen = set()
    for path in sorted((paper_dataset / "filled").glob("*.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                seen.update(row["source"].split())
                seen.update(row["target"].split())
    assert seen == lexicon_words()
    assert not seen & set(UNUSED_WORDS)
