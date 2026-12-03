"""Word classes under the tokens of Fig 7 (``attentionvis.labels``).

The reference labels come from the research repository: its ``attentionvis.labels.position_labels`` was run with its
own interpreter on the same frame and words. Its labels read ``det subj``, ``rel subj RC``, ...; the figure prints
the first word of each.
"""

from __future__ import annotations

from attentionvis.labels import WORD_CLASSES, word_classes
from grammar.frames import frame
from grammar.lexicalise import Lexicalisation, NounSlot, VerbSlot
from grammar.linearise import realise

RESEARCH_LABELS = ("<bos>", "det subj", "adj subj", "noun subj", "rel subj RC", "verb subj RC", "verb matrix", "adv matrix",
                   "noun obj")
"""Labels of ``<bos> the angry dog who naps chases quickly cats`` (frame F006) in the research repository."""


def test_constants():
    assert dict(WORD_CLASSES) == {"DET": "det", "ADJ": "adj", "N": "noun", "REL": "rel", "V": "verb", "ADV": "adv"}


def test_word_classes_of_a_sentence_with_every_class():
    lex = Lexicalisation({"S.subj": NounSlot("dog", "sg", "the", "angry", "who"), "S.obj": NounSlot("cat", "pl", None, None)},
                         {"S": VerbSlot("chases", "quickly", "S.subj"), "S.subj.rc_sgap": VerbSlot("naps", None, "S.subj")})
    pair = realise(frame("F006").clause, lex)
    assert pair.head_initial == ("the", "angry", "dog", "who", "naps", "chases", "quickly", "cats")
    classes = word_classes(pair)
    assert classes == ("", "det", "adj", "noun", "rel", "verb", "verb", "adv", "noun")
    assert classes == ("", *(label.split()[0] for label in RESEARCH_LABELS[1:]))
    assert len(classes) == len(pair.head_initial) + 1  # <bos> and the head-initial words


def test_absent_optional_words_have_no_entry():
    lex = Lexicalisation({"S.subj": NounSlot("dog", "sg", None, None), "S.obj": NounSlot("cat", "sg", None, None)},
                         {"S": VerbSlot("chases", None, "S.subj")})
    assert word_classes(realise(frame("F002").clause, lex)) == ("", "noun", "verb", "noun")
