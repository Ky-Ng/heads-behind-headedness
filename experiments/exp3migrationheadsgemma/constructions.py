"""The English sentences of Table 5 (Sec 6, App. B.2): the nine constructions ``(s, o)`` with relative clauses.

A construction ``(s, o)`` has ``s`` relative clauses nested at the matrix subject and ``o`` at the matrix object
(0: a bare noun, 1: one clause, 2: a clause inside a clause). Every clause is transitive and is either a subject-gap
clause (``the N that V the N``) or an object-gap clause (``the N that the N V``). At degree 2 the inner clause sits on
the one noun inside the outer clause. A *frame* here is one sentence shape of a construction: a choice of gap type
for each of its clauses. A construction has ``2 ** (s + o)`` frames, 49 in all, and its sentences cycle through
them so that the gap types are mixed evenly.

These sentences are written for Gemma and are independent of the toy grammar of Sec 3.1: the relativizer is always
``that``, the determiner always ``the``, and the nouns and verbs are the word lists of ``config.py``.

Each frame also carries the head-final order of a correct translation (every clause before its head noun, every verb
at the end of its clause), which is the same for Japanese and Korean. The judges are shown it
(``judging.expected_structure``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import product

from experiments.exp3migrationheadsgemma.config import CONSTRUCTIONS, GAPS
from experiments.exp3migrationheadsgemma.stimuli import Language


@dataclass(frozen=True)
class Frame:
    """One sentence shape of a construction.

    Parameters
    ----------
    name : str
        ``subject_<gaps>__object_<gaps>``, as stored in the column ``frame`` of the translation files.
    english : str
        Template over the noun slots ``{n1} ..`` and verb slots ``{v1} ..``, numbered in English order; every other
        word is ``the`` or ``that``.
    head_final : tuple[tuple[str, str], ...]
        The slots in the order of a head-final translation, each with the role its particle marks: ``topic`` (the
        matrix subject), ``nominative`` (the subject stated inside a relative clause), ``object``, or ``""`` for a
        verb.

    Examples
    --------
    >>> frame = build_frame(("object_gap",), ())
    >>> frame.english, frame.slots, frame.n_nouns, frame.n_verbs
    ('the {n1} that the {n2} {v1} {v2} the {n3}', ('n2', 'v1', 'n1', 'n3', 'v2'), 3, 2)
    """

    name: str
    english: str
    head_final: tuple[tuple[str, str], ...]

    @property
    def slots(self) -> tuple[str, ...]:
        """Slot names in head-final order.

        Returns
        -------
        tuple[str, ...]

        Examples
        --------
        >>> build_frame((), ()).slots
        ('n1', 'n2', 'v1')
        """
        return tuple(slot for slot, _ in self.head_final)

    @property
    def n_nouns(self) -> int:
        """Number of noun slots.

        Returns
        -------
        int

        Examples
        --------
        >>> build_frame(("subject_gap", "object_gap"), ("subject_gap",)).n_nouns
        5
        """
        return sum(slot.startswith("n") for slot in self.slots)

    @property
    def n_verbs(self) -> int:
        """Number of verb slots.

        Returns
        -------
        int

        Examples
        --------
        >>> build_frame(("subject_gap", "object_gap"), ("subject_gap",)).n_verbs
        4
        """
        return sum(slot.startswith("v") for slot in self.slots)


@dataclass(frozen=True)
class FrameSentence:
    """A frame filled with words.

    Parameters
    ----------
    frame : Frame
    nouns, verbs : tuple[str, ...]
        English words for ``n1 ..`` and ``v1 ..``.

    Examples
    --------
    >>> s = FrameSentence(build_frame((), ("object_gap",)), ("dog", "bird", "cat"), ("watches", "chases"))
    >>> s.english, s.word("v2")
    ('the dog watches the bird that the cat chases', 'chases')
    """

    frame: Frame
    nouns: tuple[str, ...]
    verbs: tuple[str, ...]

    def word(self, slot: str) -> str:
        """The English word in a slot.

        Parameters
        ----------
        slot : str
            ``n1``, ``v2``, ...

        Returns
        -------
        str

        Examples
        --------
        >>> FrameSentence(build_frame((), ()), ("dog", "cat"), ("chases",)).word("n2")
        'cat'
        """
        return (self.nouns if slot.startswith("n") else self.verbs)[int(slot[1:]) - 1]

    @property
    def words(self) -> tuple[str, ...]:
        """The English words in order.

        Returns
        -------
        tuple[str, ...]

        Examples
        --------
        >>> FrameSentence(build_frame((), ()), ("dog", "cat"), ("chases",)).words
        ('the', 'dog', 'chases', 'the', 'cat')
        """
        return tuple(self.word(w[1:-1]) if w.startswith("{") else w for w in self.frame.english.split())

    @property
    def english(self) -> str:
        """The sentence as it appears in the prompt: lower case, no final period.

        Returns
        -------
        str

        Examples
        --------
        >>> FrameSentence(build_frame(("subject_gap",), ()), ("dog", "cat", "bird"), ("chases", "watches")).english
        'the dog that chases the cat watches the bird'
        """
        return " ".join(self.words)


def _noun_phrase(gaps: tuple[str, ...], english: list[list[str]], role: str) -> list[tuple[list[str], str]]:
    """Append a noun phrase to ``english`` and return its words in head-final order, the head noun last.

    Words are one-element lists ``[category]``, shared between ``english`` and the returned order, so that the slots
    can be numbered in English order afterwards (in :func:`build_frame`).

    Parameters
    ----------
    gaps : tuple[str, ...]
        Gap types of the clauses nested at the head noun, outermost first; empty for a bare noun.
    english : list[list[str]]
        The English sentence so far; the phrase's words are appended to it in English order.
    role : str
        Role of the head noun (``topic``, ``nominative`` or ``object``).

    Returns
    -------
    list[tuple[list[str], str]]
        ``(word, role)`` in head-final order; the role of a verb is ``""``.

    Examples
    --------
    ``the N that the N V`` is rendered clause first: clause subject, clause verb, head noun.

    >>> english = []
    >>> order = _noun_phrase(("object_gap",), english, "topic")
    >>> [word[0] for word in english], [(word[0], role) for word, role in order]
    (['the', 'n', 'that', 'the', 'n', 'v'], [('n', 'nominative'), ('v', ''), ('n', 'topic')])
    """
    head = ["n"]
    english += [["the"], head]
    if not gaps:
        return [(head, role)]
    verb = ["v"]
    english.append(["that"])
    if gaps[0] == "subject_gap":
        english.append(verb)
        inner = _noun_phrase(gaps[1:], english, "object")
    else:
        inner = _noun_phrase(gaps[1:], english, "nominative")
        english.append(verb)
    return [*inner, (verb, ""), (head, role)]


def build_frame(subject_gaps: tuple[str, ...], object_gaps: tuple[str, ...]) -> Frame:
    """The frame with the given clauses on the matrix subject and on the matrix object.

    Parameters
    ----------
    subject_gaps, object_gaps : tuple[str, ...]
        Gap types (``config.GAPS``) of the clauses nested at the noun, outermost first; empty for a bare noun.

    Returns
    -------
    Frame
        Slots numbered in English order.

    Examples
    --------
    >>> frame = build_frame(("object_gap",), ())
    >>> frame.name, frame.english
    ('subject_object_gap__object_bare', 'the {n1} that the {n2} {v1} {v2} the {n3}')
    >>> frame.head_final
    (('n2', 'nominative'), ('v1', ''), ('n1', 'topic'), ('n3', 'object'), ('v2', ''))
    >>> build_frame((), ("subject_gap", "object_gap")).english
    'the {n1} {v1} the {n2} that {v2} the {n3} that the {n4} {v3}'
    """
    english: list[list[str]] = []
    subject = _noun_phrase(subject_gaps, english, "topic")
    matrix_verb = ["v"]
    english.append(matrix_verb)
    order = [*subject, *_noun_phrase(object_gaps, english, "object"), (matrix_verb, "")]
    counts = {"n": 0, "v": 0}
    for word in english:  # number the slots in English order, in place
        if word[0] in counts:
            counts[word[0]] += 1
            word[0] = f"{word[0]}{counts[word[0]]}"
    name = f"subject_{'_then_'.join(subject_gaps) or 'bare'}__object_{'_then_'.join(object_gaps) or 'bare'}"
    return Frame(name=name,
                 english=" ".join(w[0] if w[0] in ("the", "that") else "{" + w[0] + "}" for w in english),
                 head_final=tuple((slot, role) for (slot,), role in order))


def construction_frames(construction: tuple[int, int]) -> list[Frame]:
    """Every frame of a construction: all combinations of gap types for its clauses.

    Parameters
    ----------
    construction : tuple[int, int]
        ``(s, o)``.

    Returns
    -------
    list[Frame]
        ``2 ** (s + o)`` frames.

    Examples
    --------
    >>> [len(construction_frames(construction)) for construction in CONSTRUCTIONS]
    [1, 2, 4, 2, 4, 8, 4, 8, 16]
    >>> [frame.english for frame in construction_frames((0, 1))]
    ['the {n1} {v1} the {n2} that {v2} the {n3}', 'the {n1} {v1} the {n2} that the {n3} {v2}']
    """
    subject, obj = construction
    return [build_frame(s, o) for s in product(GAPS, repeat=subject) for o in product(GAPS, repeat=obj)]


def construction_sentences(language: Language, construction: tuple[int, int], n: int, seed: int) -> list[FrameSentence]:
    """``n`` random sentences of a construction, cycling through its frames so that the gap types are evenly mixed.

    Nouns are distinct within a sentence; verbs are distinct and start with different target-language tokens. No
    sentence is repeated. The random stream depends on the seed, the language's name and the construction.

    Parameters
    ----------
    language : Language
        Supplies the nouns and verbs.
    construction : tuple[int, int]
        ``(s, o)``, a tuple of two ints (its ``repr`` is part of the seed).
    n : int
    seed : int

    Returns
    -------
    list[FrameSentence]

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.stimuli import JAPANESE, KOREAN
    >>> construction_sentences(JAPANESE, (0, 0), 2, 0)[0].english
    'the tiger grabs the snake'
    >>> sentences = construction_sentences(KOREAN, (1, 0), 4, 0)
    >>> [s.frame.name for s in sentences[:2]]
    ['subject_subject_gap__object_bare', 'subject_object_gap__object_bare']
    >>> len({s.english for s in sentences}), len(sentences[0].english.split())
    (4, 9)
    """
    frames = construction_frames(construction)
    rng, out, seen = random.Random(f"{seed}/{language.name}/{construction}"), [], set()
    while len(out) < n:
        frame = frames[len(out) % len(frames)]
        nouns = tuple(rng.sample(list(language.nouns), frame.n_nouns))
        verbs = tuple(rng.sample(list(language.verbs), frame.n_verbs))
        if len({language.verbs[v] for v in verbs}) < frame.n_verbs or (frame.name, nouns, verbs) in seen:
            continue
        seen.add((frame.name, nouns, verbs))
        out.append(FrameSentence(frame, nouns, verbs))
    return out
