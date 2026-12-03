"""Word lists, valid-translation check, candidate sentences and pairing (``stimuli``), and the 32 stored pairs."""

from __future__ import annotations

import hashlib

import pytest

from experiments.exp3migrationheadsgemma.config import N_CANDIDATES, N_PAIRS, N_PREFILL, NOUNS, PATCHING, SEED, VERBS
from experiments.exp3migrationheadsgemma.patching import result_path
from experiments.exp3migrationheadsgemma.result import PatchingResult
from experiments.exp3migrationheadsgemma.stimuli import (
    JAPANESE, KOREAN, LANGUAGES, Sentence, candidate_sentences, draw_pairs, expected_pieces, follows_template, language_of, verb_piece,
)

CANDIDATES_SHA256 = {
    # sha256 of "\n".join(sentence.english) over candidate_sentences(language, 400, 0) of the research code, computed by
    # running that code
    "japanese": "7db4212230e7ca7f950879262a1ccbc0ca2ff52a84d79be481fd616f18faecff",
    "korean": "64f35cfea6216e68d9bc9f13fff2c83ef14411c9c4d6327f0c8eefdc5d5dea72",
}

STORED_PAIRS_SHA256 = {
    # sha256 of "\n".join(f"{original} | {counterfactual}") over the 32 stored pairs, read from the original result files
    "japanese": "6d2c9d7927c62a452a7e6a1a69c15e51faf3fd71e0fe63d92a7040754baa1c30",
    "korean": "bf07eed24c5f304ae79bd9923837d6ddc4dc1b7ee6fa29715100f724386b0bfe",
}


def test_japanese_word_lists():
    assert dict(JAPANESE.nouns) == {
        "bear": "熊", "bee": "蜂", "bird": "鳥", "cat": "猫", "chicken": "鶏", "cow": "牛", "crane": "鶴", "deer": "鹿", "dog": "犬",
        "fish": "魚", "fox": "狐", "hawk": "鷹", "horse": "馬", "monkey": "猿", "pig": "豚", "pigeon": "鳩", "sheep": "羊", "snake": "蛇",
        "tiger": "虎", "wolf": "狼"}
    assert dict(JAPANESE.verbs) == {
        "bites": "噛", "chases": "追い", "drags": "引っ", "follows": "追い", "grabs": "掴", "hugs": "抱", "kicks": "蹴", "mocks": "嘲",
        "observes": "観察", "pushes": "押し", "rescues": "助", "upsets": "驚", "visits": "訪", "watches": "眺"}
    assert list(JAPANESE.nouns) == sorted(JAPANESE.nouns) and list(JAPANESE.verbs) == sorted(JAPANESE.verbs)
    assert (JAPANESE.name, JAPANESE.subject_particles, JAPANESE.object_particles, JAPANESE.spaced) == ("Japanese", ("は", "が"), ("を",), False)
    assert JAPANESE.example == (Sentence("dog", "chases", "cat"), Sentence("bird", "hugs", "horse"))


def test_korean_word_lists():
    assert dict(KOREAN.nouns) == {"bee": "벌", "bird": "새", "cow": "소", "crab": "게", "crane": "학", "dog": "개", "dragon": "용", "sheep": "양"}
    assert dict(KOREAN.verbs) == {
        "bites": "물", "drags": "끌", "follows": "따라", "grabs": "잡", "ignores": "무", "lifts": "들어", "mocks": "비", "observes": "관",
        "pushes": "밀", "rescues": "구", "sees": "본", "touches": "만", "upsets": "놀", "visits": "방문", "watches": "바라"}
    assert list(KOREAN.nouns) == sorted(KOREAN.nouns) and list(KOREAN.verbs) == sorted(KOREAN.verbs)
    assert (KOREAN.name, KOREAN.subject_particles, KOREAN.object_particles, KOREAN.spaced) == \
        ("Korean", ("는", "은", "가", "이"), ("를", "을"), True)
    assert KOREAN.example == (Sentence("dog", "follows", "bird"), Sentence("cow", "grabs", "crab"))


def test_languages_wrap_the_word_lists_of_config():
    assert list(LANGUAGES) == ["japanese", "korean"] and LANGUAGES["japanese"] is JAPANESE and LANGUAGES["korean"] is KOREAN
    for key, language in LANGUAGES.items():
        assert language.nouns is NOUNS[key] and language.verbs is VERBS[key]  # the mappings themselves, so in their order
        assert language_of(key) == language


@pytest.mark.parametrize("key", LANGUAGES)
def test_word_lists_are_consistent(key):
    language = LANGUAGES[key]
    assert len(set(language.nouns.values())) == len(language.nouns)  # every noun has its own token
    for sentence in language.example:
        assert sentence.subject in language.nouns and sentence.object in language.nouns and sentence.verb in language.verbs
    with pytest.raises(TypeError):
        language.nouns["owl"] = "x"  # read-only


def test_only_japanese_chases_and_follows_share_a_verb_token():
    shared = {(a, b) for a in JAPANESE.verbs for b in JAPANESE.verbs if a < b and JAPANESE.verbs[a] == JAPANESE.verbs[b]}
    assert shared == {("chases", "follows")}
    assert len(set(KOREAN.verbs.values())) == len(KOREAN.verbs)


@pytest.mark.parametrize("key, n_sentences", [("japanese", 20 * 14 * 19), ("korean", 8 * 15 * 7)])
def test_candidate_sentences(key, n_sentences):
    language = LANGUAGES[key]
    candidates = candidate_sentences(language, N_CANDIDATES, SEED)
    assert candidates[:2] == list(language.example) and len(candidates) == len(set(candidates)) == N_CANDIDATES + 2
    assert all(s.subject != s.object for s in candidates)
    assert candidate_sentences(language, 10, SEED) == candidates[:12]  # a shorter list is a prefix
    assert len(candidate_sentences(language, 10 ** 6, SEED)) == n_sentences  # every combination, the examples first


@pytest.mark.parametrize("key", LANGUAGES)
def test_candidate_stream_is_the_one_of_the_research_code(key):
    """The 402 seed-0 candidates in order, against the digest of the original ``candidate_sentences(language, 400, 0)``."""
    candidates = candidate_sentences(LANGUAGES[key], N_CANDIDATES, SEED)
    assert hashlib.sha256("\n".join(s.english for s in candidates).encode()).hexdigest() == CANDIDATES_SHA256[key]


def test_first_candidates():
    assert [s.english for s in candidate_sentences(KOREAN, 2, 0)] == [
        "the dog follows the bird", "the cow grabs the crab", "the dog bites the sheep", "the crab observes the bird"]


def test_follows_template_checks_every_position():
    sentence = Sentence("dog", "follows", "bird")
    good = ["개", "는", "▁새", "를", "▁따라", "간다", "."]
    assert expected_pieces(KOREAN, sentence) == (("개",), ("는", "은", "가", "이"), ("▁새",), ("를", "을"), ("▁따라",))
    assert follows_template(KOREAN, sentence, good)
    assert follows_template(KOREAN, sentence, ["개", "가", *good[2:]])
    for position, wrong in enumerate(["강", "와", "▁소", "에게", "▁"]):
        assert not follows_template(KOREAN, sentence, [*good[:position], wrong, *good[position + 1:]])
    assert not follows_template(KOREAN, sentence, good[:4])
    assert verb_piece(KOREAN, "follows") == "▁따라" and verb_piece(JAPANESE, "follows") == "追い"


@pytest.mark.parametrize("key", LANGUAGES)
def test_pairs_share_no_noun_and_no_verb_token(key):
    language = LANGUAGES[key]
    pairs = draw_pairs(language, candidate_sentences(language, 200, SEED), N_PAIRS)
    assert len(pairs) == N_PAIRS
    used = [s for pair in pairs for s in pair]
    assert len(set(used)) == len(used)
    for original, other in pairs:
        assert not {original.subject, original.object} & {other.subject, other.object}
        assert verb_piece(language, original.verb) != verb_piece(language, other.verb)


def test_draw_pairs_returns_fewer_when_the_sentences_run_out():
    valid = [Sentence("dog", "chases", "cat"), Sentence("dog", "hugs", "pig"), Sentence("fox", "follows", "bee")]
    assert draw_pairs(JAPANESE, valid, 5) == [(valid[1], valid[2])]  # chases / follows share a token; the dog is shared


@pytest.mark.parametrize("key, first, last, highest_index", [
    ("japanese", ("the dog chases the cat", "the fox watches the deer"), ("the crane observes the cat", "the dog kicks the bear"), 81),
    ("korean", ("the dog follows the bird", "the cow grabs the crab"), ("the dragon lifts the cow", "the crab mocks the bird"), 92),
])
def test_the_stored_pairs_come_from_these_candidates_by_this_pairing(key, first, last, highest_index):
    """The 32 pairs of the stored results: the same for the three targets, and reproduced by ``draw_pairs``.

    Which sentences were valid is known only from the model, but the 64 paired ones are stored. Pairing them again
    in candidate order must give the stored pairs, since ``draw_pairs`` takes sentences in order.
    """
    language = LANGUAGES[key]
    results = [PatchingResult.load(result_path(PATCHING, key, target)) for target in N_PREFILL]
    stored = [(str(a), str(b)) for a, b in zip(results[0].original_english, results[0].counterfactual_english)]
    assert all([(str(a), str(b)) for a, b in zip(r.original_english, r.counterfactual_english)] == stored for r in results)
    assert len(stored) == N_PAIRS and stored[0] == first and stored[-1] == last
    assert hashlib.sha256("\n".join(f"{a} | {b}" for a, b in stored).encode()).hexdigest() == STORED_PAIRS_SHA256[key]
    index = {s.english: i for i, s in enumerate(candidate_sentences(language, N_CANDIDATES, SEED))}
    used = sorted({english for pair in stored for english in pair}, key=index.__getitem__)  # KeyError if not a candidate
    assert len(used) == 2 * N_PAIRS and index[used[-1]] == highest_index
    sentences = [Sentence(*(english.split()[i] for i in (1, 2, 4))) for english in used]
    assert [(a.english, b.english) for a, b in draw_pairs(language, sentences, N_PAIRS)] == stored


def test_the_japanese_example_counterfactual_was_not_valid():
    """``the bird hugs the horse`` is tried second but is in no stored pair, so Fig 9a shows fox / watches / deer."""
    result = PatchingResult.load(result_path(PATCHING, "japanese", "matrix_verb"))
    assert "the bird hugs the horse" not in {*map(str, result.original_english), *map(str, result.counterfactual_english)}
