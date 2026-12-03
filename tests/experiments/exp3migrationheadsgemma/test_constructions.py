"""The construction sentences of Table 5 (``constructions``): frames built by rule, and the seeded sentences."""

from __future__ import annotations

import hashlib

import pytest

from experiments.exp3migrationheadsgemma.config import CONSTRUCTIONS, GAPS, N_PER_CONSTRUCTION, SEED, TABLE5
from experiments.exp3migrationheadsgemma.constructions import Frame, FrameSentence, build_frame, construction_frames, construction_sentences
from experiments.exp3migrationheadsgemma.judging import expected_structure
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES
from experiments.exp3migrationheadsgemma.translation import read_rows, translations_path

FRAMES_SHA256 = "b977462ca4b25a138705856ce5f27244c29114535d3d140a52b49580d2373644"
"""sha256 of "\\n".join(f"{name}|{english}|{head-final order}") over the 49 frames of the research code (its ``cell_frames``
over its nine cells), computed by running that code."""

SENTENCES_SHA256 = {
    # sha256 of "\n".join(f"{construction}|{frame name}|{english}|{expected structure}") over the 450 sentences per
    # language of the research code (cell_sentences(language, cell, 50, 0) and expected_structure), computed by running it
    "japanese": "9e3feb4970256dd3db722ab21acbbbe97939996d0b868455d2e6bffcfd788fff",
    "korean": "10352e947a479814052ecc40876a017984b8b89eac55d56d9bf4fa266cf2a849",
}

HAND_WRITTEN = {
    # English template -> head-final order, written out by hand for the eight shapes with one or two clauses on one noun
    "the {n1} that {v1} the {n2} {v2} the {n3}": "n2:object v1 n1:topic n3:object v2",
    "the {n1} {v1} the {n2} that {v2} the {n3}": "n1:topic n3:object v2 n2:object v1",
    "the {n1} that the {n2} {v1} {v2} the {n3}": "n2:nominative v1 n1:topic n3:object v2",
    "the {n1} {v1} the {n2} that the {n3} {v2}": "n1:topic n3:nominative v2 n2:object v1",
    "the {n1} that {v1} the {n2} that {v2} the {n3} {v3} the {n4}": "n3:object v2 n2:object v1 n1:topic n4:object v3",
    "the {n1} {v1} the {n2} that {v2} the {n3} that {v3} the {n4}": "n1:topic n4:object v3 n3:object v2 n2:object v1",
    "the {n1} that the {n2} that the {n3} {v1} {v2} {v3} the {n4}": "n3:nominative v1 n2:nominative v2 n1:topic n4:object v3",
    "the {n1} {v1} the {n2} that the {n3} that the {n4} {v2} {v3}": "n1:topic n4:nominative v2 n3:nominative v3 n2:object v1",
}


def test_the_rule_reproduces_hand_written_frames():
    built = {frame.english: frame for construction in CONSTRUCTIONS for frame in construction_frames(construction)}
    assert len(built) == 49
    for english, order in HAND_WRITTEN.items():
        expected = tuple(tuple((part.split(":") + [""])[:2]) for part in order.split())
        assert built[english].head_final == expected, english


def test_frames_are_the_ones_of_the_research_code():
    frames = [f"{f.name}|{f.english}|{f.head_final}" for construction in CONSTRUCTIONS for f in construction_frames(construction)]
    assert len(frames) == 49 and hashlib.sha256("\n".join(frames).encode()).hexdigest() == FRAMES_SHA256


@pytest.mark.parametrize("construction", CONSTRUCTIONS)
def test_frames_have_the_degrees_of_their_construction(construction):
    frames = construction_frames(construction)
    assert len(frames) == 2 ** sum(construction) and len({frame.name for frame in frames}) == len(frames)
    for frame in frames:
        words = frame.english.split()
        matrix_verb = frame.slots[-1]
        split = words.index("{" + matrix_verb + "}")
        assert (words[:split].count("that"), words[split:].count("that")) == construction
        assert frame.n_nouns == 2 + sum(construction) and frame.n_verbs == 1 + sum(construction)
        assert [role for _, role in frame.head_final].count("topic") == 1 and frame.head_final[-1] == (matrix_verb, "")
        assert sorted(frame.slots) == sorted(w[1:-1] for w in words if w.startswith("{"))
        assert {w for w in words if not w.startswith("{")} <= {"the", "that"}  # the relativizer is always "that"


def test_a_clause_comes_before_its_head_noun_and_ends_with_its_verb():
    frame = build_frame(("subject_gap", "object_gap"), ())  # the n1 that v1 the n2 that the n3 v2 v3 the n4
    assert frame.name == "subject_subject_gap_then_object_gap__object_bare"
    assert frame.english == "the {n1} that {v1} the {n2} that the {n3} {v2} {v3} the {n4}"
    assert frame.head_final == (("n3", "nominative"), ("v2", ""), ("n2", "object"), ("v1", ""), ("n1", "topic"), ("n4", "object"), ("v3", ""))
    assert GAPS == ("subject_gap", "object_gap")
    assert build_frame((), ()) == Frame("subject_bare__object_bare", "the {n1} {v1} the {n2}", (("n1", "topic"), ("n2", "object"), ("v1", "")))


def test_frame_sentence():
    sentence = FrameSentence(build_frame(("object_gap",), ()), ("horse", "monkey", "bee"), ("grabs", "observes"))
    assert sentence.english == "the horse that the monkey grabs observes the bee"
    assert sentence.words == ("the", "horse", "that", "the", "monkey", "grabs", "observes", "the", "bee")
    assert [sentence.word(slot) for slot in sentence.frame.slots] == ["monkey", "grabs", "horse", "bee", "observes"]


@pytest.mark.parametrize("key", LANGUAGES)
@pytest.mark.parametrize("construction", CONSTRUCTIONS)
def test_sentences_mix_the_gap_types_evenly(key, construction):
    language = LANGUAGES[key]
    sentences = construction_sentences(language, construction, 48, SEED)
    assert sentences == construction_sentences(language, construction, 48, SEED) and len({s.english for s in sentences}) == 48
    counts: dict[str, int] = {}
    for sentence in sentences:
        counts[sentence.frame.name] = counts.get(sentence.frame.name, 0) + 1
        assert len(set(sentence.nouns)) == len(sentence.nouns)
        assert len({language.verbs[v] for v in sentence.verbs}) == len(sentence.verbs)
        assert set(sentence.nouns) <= set(language.nouns) and set(sentence.verbs) <= set(language.verbs)
    assert set(counts.values()) == {48 // 2 ** sum(construction)}


@pytest.mark.parametrize("key", LANGUAGES)
def test_sentences_are_the_ones_of_the_research_code_and_of_the_stored_translations(key):
    """All 450 sentences of a language: equal to the research code's (digest) and to the English column that Gemma translated."""
    language = LANGUAGES[key]
    lines, english = [], []
    for construction in CONSTRUCTIONS:
        for sentence in construction_sentences(language, construction, N_PER_CONSTRUCTION, SEED):
            lines.append(f"{construction}|{sentence.frame.name}|{sentence.english}|{expected_structure(sentence)}")
            english.append(sentence.english)
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == SENTENCES_SHA256[key]
    assert english == [row["english"] for row in read_rows(translations_path(TABLE5, key))]


def test_first_sentences():
    assert [s.english for s in construction_sentences(LANGUAGES["japanese"], (0, 0), 2, SEED)] == \
        ["the tiger grabs the snake", "the cow chases the fox"]
    assert construction_sentences(LANGUAGES["japanese"], (2, 2), 6, SEED)[5].english == \
        "the wolf that rescues the fox that the cow observes hugs the chicken that drags the pig that the sheep watches"
