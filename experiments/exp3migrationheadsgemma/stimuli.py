"""Stimuli of the Gemma patching runs (Sec 6, Figs 9-11): ``the N V the N`` sentences over the Japanese / Korean word lists.

Sec 6 patches only the construction (0, 0): one clause, no relative clause. A sentence is *valid* for a language when
Gemma's own greedy translation starts with exactly

    subject noun, subject particle, object noun, object particle, first token of the verb

with the nouns and the verb token of the word lists (:func:`expected_pieces`). The tokens before the scored one are
then the prefilled answer, so nothing is forced on the model that it would not write itself.

The word lists themselves are in ``config.py`` (``NOUNS``, ``VERBS``, the particles), with how they were obtained;
this module wraps them per language (:data:`LANGUAGES`) and holds the rules that use them. Both determiners are
``the`` because Gemma then writes bare nouns.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from experiments.exp3migrationheadsgemma.config import (
    EXAMPLE_PAIRS, LANGUAGE_NAMES, NOUNS, OBJECT_PARTICLES, SPACE, SPACED, SUBJECT_PARTICLES, VERBS,
)


@dataclass(frozen=True)
class Sentence:
    """One English sentence ``the <subject> <verb> the <object>``, the construction (0, 0).

    Parameters
    ----------
    subject, verb, object : str
        English words: singular nouns and a third-person-singular transitive verb.

    Examples
    --------
    >>> Sentence("dog", "chases", "cat").english
    'the dog chases the cat'
    """

    subject: str
    verb: str
    object: str

    @property
    def words(self) -> tuple[str, ...]:
        """The five English words in order.

        Returns
        -------
        tuple[str, ...]

        Examples
        --------
        >>> Sentence("dog", "chases", "cat").words
        ('the', 'dog', 'chases', 'the', 'cat')
        """
        return ("the", self.subject, self.verb, "the", self.object)

    @property
    def english(self) -> str:
        """The sentence as it appears in the prompt: lower case, no final period.

        Returns
        -------
        str

        Examples
        --------
        >>> Sentence("fox", "watches", "deer").english
        'the fox watches the deer'
        """
        return " ".join(self.words)


@dataclass(frozen=True)
class Language:
    """A head-final target language: its word lists and the token shape of the start of a translation.

    Parameters
    ----------
    name : str
        As written in the prompt.
    nouns : Mapping[str, str]
        English noun -> the target noun, one token in both slots.
    verbs : Mapping[str, str]
        English verb -> the first token of the verb Gemma writes.
    subject_particles, object_particles : tuple[str, ...]
        Tokens accepted after the subject noun and after the object noun.
    spaced : bool
        True when words after the first carry the word-boundary mark (Korean is written with spaces).
    example : tuple[Sentence, Sentence]
        Original and counterfactual tried first. Pair 1 gives the figures their column labels, so the labels are
        these two sentences when both are valid.

    Examples
    --------
    >>> JAPANESE.name, len(JAPANESE.nouns), len(JAPANESE.verbs), JAPANESE.spaced
    ('Japanese', 20, 14, False)
    >>> KOREAN.name, len(KOREAN.nouns), len(KOREAN.verbs), KOREAN.spaced
    ('Korean', 8, 15, True)
    """

    name: str
    nouns: Mapping[str, str]
    verbs: Mapping[str, str]
    subject_particles: tuple[str, ...]
    object_particles: tuple[str, ...]
    spaced: bool
    example: tuple[Sentence, Sentence]


def language_of(key: str) -> Language:
    """The word lists of ``config.py`` for one language, as a :class:`Language`.

    Parameters
    ----------
    key : str
        Key of ``config.LANGUAGE_NAMES``.

    Returns
    -------
    Language
        Its mappings are the read-only mappings of ``config.py`` themselves, in their order.

    Examples
    --------
    >>> korean = language_of("korean")
    >>> korean.name, korean.nouns["dog"], korean.verbs["follows"], korean.object_particles, korean.spaced
    ('Korean', '개', '따라', ('를', '을'), True)
    >>> [sentence.english for sentence in korean.example]
    ['the dog follows the bird', 'the cow grabs the crab']
    """
    original, counterfactual = (Sentence(*words) for words in EXAMPLE_PAIRS[key])
    return Language(name=LANGUAGE_NAMES[key], nouns=NOUNS[key], verbs=VERBS[key], subject_particles=SUBJECT_PARTICLES[key],
                    object_particles=OBJECT_PARTICLES[key], spaced=SPACED[key], example=(original, counterfactual))


LANGUAGES: Mapping[str, Language] = MappingProxyType({key: language_of(key) for key in LANGUAGE_NAMES})
"""Language key (``config.LANGUAGE_NAMES``) -> its word lists."""

JAPANESE: Language = LANGUAGES["japanese"]
"""Japanese: 20 nouns, 14 verbs."""

KOREAN: Language = LANGUAGES["korean"]
"""Korean: 8 nouns, 15 verbs."""


def verb_piece(language: Language, verb: str) -> str:
    """The token, as the tokenizer names it, that starts the translation of ``verb``.

    Parameters
    ----------
    language : Language
    verb : str
        English verb.

    Returns
    -------
    str

    Examples
    --------
    >>> verb_piece(JAPANESE, "chases"), verb_piece(KOREAN, "follows")
    ('追い', '▁따라')
    """
    return (SPACE if language.spaced else "") + language.verbs[verb]


def expected_pieces(language: Language, sentence: Sentence) -> tuple[tuple[str, ...], ...]:
    """Tokens accepted at the first five answer positions of a valid translation.

    Parameters
    ----------
    language : Language
    sentence : Sentence

    Returns
    -------
    tuple[tuple[str, ...], ...]
        Five tuples of accepted token strings: subject noun, subject particle, object noun, object particle, first
        token of the verb.

    Examples
    --------
    >>> expected_pieces(JAPANESE, Sentence("dog", "chases", "cat"))
    (('犬',), ('は', 'が'), ('猫',), ('を',), ('追い',))
    >>> expected_pieces(KOREAN, Sentence("dog", "follows", "bird"))
    (('개',), ('는', '은', '가', '이'), ('▁새',), ('를', '을'), ('▁따라',))
    """
    mark = SPACE if language.spaced else ""
    return ((language.nouns[sentence.subject],), language.subject_particles, (mark + language.nouns[sentence.object],),
            language.object_particles, (verb_piece(language, sentence.verb),))


def follows_template(language: Language, sentence: Sentence, pieces: list[str]) -> bool:
    """Whether a greedy translation starts with the accepted tokens of :func:`expected_pieces`.

    Parameters
    ----------
    language : Language
    sentence : Sentence
    pieces : list[str]
        Tokens of the model's answer, as the tokenizer names them.

    Returns
    -------
    bool

    Examples
    --------
    >>> s = Sentence("dog", "chases", "cat")
    >>> follows_template(JAPANESE, s, ["犬", "は", "猫", "を", "追い", "かける", "。"])
    True
    >>> follows_template(JAPANESE, s, ["犬", "は", "、", "猫", "を", "追い", "かける"])
    False
    """
    expected = expected_pieces(language, sentence)
    return len(pieces) >= len(expected) and all(piece in ok for piece, ok in zip(pieces, expected))


def candidate_sentences(language: Language, n: int, seed: int) -> list[Sentence]:
    """The language's example pair, then ``n`` distinct random sentences over its word lists.

    Parameters
    ----------
    language : Language
    n : int
        Random sentences after the two examples; at most every subject / verb / object combination.
    seed : int

    Returns
    -------
    list[Sentence]

    Examples
    --------
    >>> [s.english for s in candidate_sentences(KOREAN, 2, 0)]
    ['the dog follows the bird', 'the cow grabs the crab', 'the dog bites the sheep', 'the crab observes the bird']
    """
    everything = [Sentence(s, v, o) for s in language.nouns for v in language.verbs for o in language.nouns if s != o]
    rest = [s for s in everything if s not in language.example]
    random.Random(seed).shuffle(rest)
    return [*language.example, *rest[:n]]


def draw_pairs(language: Language, valid: list[Sentence], n: int) -> list[tuple[Sentence, Sentence]]:
    """Pair valid sentences into original and counterfactual, in order, each sentence used once.

    The rule of the toy experiment (Sec 4.1: "an original and counterfactual pair with disjoint lexical items"): the
    two sentences share no noun and their verbs differ. Here the verbs must also start with different target tokens,
    since that token is what is scored.

    Parameters
    ----------
    language : Language
    valid : list[Sentence]
        Sentences Gemma translates along the template, in the order of :func:`candidate_sentences`.
    n : int
        Pairs wanted.

    Returns
    -------
    list[tuple[Sentence, Sentence]]
        ``(original, counterfactual)``; fewer than ``n`` when the valid sentences run out.

    Examples
    --------
    ``follows`` starts with the same token as ``chases`` and the second sentence shares ``dog``, so the first pair is
    completed by the fourth sentence.

    >>> valid = [Sentence("dog", "chases", "cat"), Sentence("dog", "hugs", "pig"), Sentence("fox", "follows", "bee"),
    ...          Sentence("bird", "hugs", "horse")]
    >>> [(o.english, c.english) for o, c in draw_pairs(JAPANESE, valid, 1)]
    [('the dog chases the cat', 'the bird hugs the horse')]
    >>> [(o.english, c.english) for o, c in draw_pairs(JAPANESE, valid, 2)][1]
    ('the dog hugs the pig', 'the fox follows the bee')
    """
    used: set[int] = set()
    pairs: list[tuple[Sentence, Sentence]] = []
    for i, original in enumerate(valid):
        if len(pairs) == n:
            break
        if i in used:
            continue
        for j in range(i + 1, len(valid)):
            other = valid[j]
            if j in used or {original.subject, original.object} & {other.subject, other.object}:
                continue
            if verb_piece(language, original.verb) == verb_piece(language, other.verb):
                continue
            used.update((i, j))
            pairs.append((original, other))
            break
    return pairs
