"""Clause trees: the structure of one sentence of the toy grammar (paper Sec 3.1, Tables 1 and 4).

A sentence is a tree of clauses. The matrix clause has a verb, a subject and, if the verb is
transitive, an object. A noun may carry one relative clause. A relative clause is a clause with
one argument missing (the gap), in one of the three kinds of Table 4:

    subject gap, intransitive    RC -> V_in            "(the dog) which sleeps"
    subject gap, transitive      RC -> V_dp DP         "(the dog) which chases the cat"
    object gap                   RC -> DP V_dp         "(the dog) which the cat chases"

The tree fixes everything that changes word order between head-initial English and head-final
Zapanese. Words, number, determiners, adjectives and adverbs are drawn later
(``lexicalise.py``) and never change the tree.

Two written forms of a tree are used in this package:

* the **skeleton** (:func:`skeleton`, :func:`parse_skeleton`): the head-initial word order with
  ``N`` for a noun, ``V`` for a verb, ``_`` for the gap and brackets around a relative clause,
  e.g. ``N [_ V N] V N`` for "the dog which chases the cat sees the bird". ``frame_ids.py``
  stores every frame in this form.
* **paths** (:func:`clause_paths`, :func:`noun_paths`): every clause and every noun has a
  dotted path from the matrix clause ``S``. ``S.subj`` is the matrix subject,
  ``S.subj.rc_sgap`` the subject-gap relative clause on it, ``S.subj.rc_sgap.obj`` that
  clause's object. Paths are the keys of the word slots (``lexicalise.py``,
  ``linearise.py``) and the ``clause_path`` column of ``frames.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass

V_IN: str = "V_in"
"""Verb class of an intransitive verb (Table 3, class V_in)."""
V_DP: str = "V_dp"
"""Verb class of a transitive verb, one that takes a DP object (Table 3, class V_dp)."""
SUBJECT_GAP: str = "rc_sgap"
"""Path segment of a subject-gap relative clause (Table 4 rows 5 and 6). Spelled as in the research code: the
segment is part of every path, and the paths of all frames are compared with the research code's in the tests."""
OBJECT_GAP: str = "rc_ogap"
"""Path segment of an object-gap relative clause (Table 4 row 7); spelled as in the research code, like
:data:`SUBJECT_GAP`."""
MATRIX: str = "S"
"""Path of the matrix clause: the start symbol ``S`` of Table 4."""


@dataclass(frozen=True)
class Noun:
    """A noun, optionally carrying one relative clause.

    Parameters
    ----------
    rc : Clause or None
        The relative clause attached to the noun: a clause with exactly one gap. ``None`` for a
        noun without a relative clause.

    Examples
    --------
    >>> Noun().rc is None, Noun(Clause(V_IN)).rc_type, Noun(Clause(V_DP, Noun(), None)).rc_type
    (True, 'rc_sgap', 'rc_ogap')
    """

    rc: Clause | None = None

    def __post_init__(self) -> None:
        """Reject a relative clause without a gap.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``rc`` is a full clause.

        Examples
        --------
        >>> Noun(Clause(V_DP, Noun(), Noun()))
        Traceback (most recent call last):
        ValueError: a relative clause must have a gap
        """
        if self.rc is not None and self.rc.gap is None:
            raise ValueError("a relative clause must have a gap")

    @property
    def rc_type(self) -> str | None:
        """Gap type of the relative clause, :data:`SUBJECT_GAP` or :data:`OBJECT_GAP`; ``None`` without one.

        Returns
        -------
        str or None

        Examples
        --------
        >>> Noun(Clause(V_DP, None, Noun())).rc_type
        'rc_sgap'
        """
        return None if self.rc is None else self.rc.gap


@dataclass(frozen=True)
class Clause:
    """One clause: a verb class, a subject and an object.

    Parameters
    ----------
    vclass : str
        :data:`V_IN` or :data:`V_DP`.
    subj : Noun or None
        The subject; ``None`` is the gap of a subject-gap relative clause.
    obj : Noun or None
        The object of a :data:`V_DP` verb; ``None`` for a :data:`V_IN` verb, and the gap of an
        object-gap relative clause.

    Raises
    ------
    ValueError
        If the verb class is unknown, an intransitive verb has an object, or both arguments of a
        transitive verb are missing.

    Examples
    --------
    >>> Clause(V_DP, Noun(), Noun()).gap is None       # a matrix clause: no gap
    True
    >>> Clause(V_IN).gap, Clause(V_DP, None, Noun()).gap, Clause(V_DP, Noun(), None).gap
    ('rc_sgap', 'rc_sgap', 'rc_ogap')
    """

    vclass: str
    subj: Noun | None = None
    obj: Noun | None = None

    def __post_init__(self) -> None:
        """Reject a clause that no rule of Table 4 derives.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            For an unknown verb class, an intransitive verb with an object, or a transitive verb with
            neither argument.

        Examples
        --------
        >>> Clause("V_cp", Noun())
        Traceback (most recent call last):
        ValueError: unknown verb class 'V_cp'
        >>> Clause(V_IN, Noun(), Noun())
        Traceback (most recent call last):
        ValueError: an intransitive verb takes no object
        >>> Clause(V_DP)
        Traceback (most recent call last):
        ValueError: a transitive clause has at most one gap
        """
        if self.vclass not in (V_IN, V_DP):
            raise ValueError(f"unknown verb class {self.vclass!r}")
        if self.vclass == V_IN and self.obj is not None:
            raise ValueError("an intransitive verb takes no object")
        if self.vclass == V_DP and self.subj is None and self.obj is None:
            raise ValueError("a transitive clause has at most one gap")

    @property
    def gap(self) -> str | None:
        """Which argument is missing: :data:`SUBJECT_GAP`, :data:`OBJECT_GAP`, or ``None`` for a full clause.

        Returns
        -------
        str or None

        Examples
        --------
        >>> Clause(V_IN, Noun()).gap is None, Clause(V_IN).gap
        (True, 'rc_sgap')
        """
        if self.subj is None:
            return SUBJECT_GAP
        if self.vclass == V_DP and self.obj is None:
            return OBJECT_GAP
        return None

    def nouns(self) -> tuple[tuple[str, Noun], ...]:
        """The nouns of this clause that are present, subject first.

        Returns
        -------
        tuple[tuple[str, Noun], ...]
            ``("subj", noun)`` and / or ``("obj", noun)``.

        Examples
        --------
        >>> [slot for slot, _ in Clause(V_DP, None, Noun()).nouns()]
        ['obj']
        """
        return tuple((slot, noun) for slot, noun in (("subj", self.subj), ("obj", self.obj)) if noun is not None)

    def depth(self) -> int:
        """Height of the tree: the largest number of relative clauses nested inside one another.

        Returns
        -------
        int
            0 for a clause without relative clauses.

        Examples
        --------
        >>> Clause(V_DP, Noun(), Noun()).depth(), parse_skeleton("N [_ V N [_ V]] V").depth()
        (0, 2)
        """
        return max((1 + noun.rc.depth() for _, noun in self.nouns() if noun.rc is not None), default=0)


def clause_paths(clause: Clause, path: str = MATRIX) -> list[tuple[str, Clause]]:
    """Every clause of a tree with its path, in head-initial (preorder) order.

    Parameters
    ----------
    clause : Clause
    path : str
        Path of ``clause`` itself.

    Returns
    -------
    list[tuple[str, Clause]]

    Examples
    --------
    >>> [(p, c.vclass) for p, c in clause_paths(parse_skeleton("N [_ V N [N V _]] V N"))]
    [('S', 'V_dp'), ('S.subj.rc_sgap', 'V_dp'), ('S.subj.rc_sgap.obj.rc_ogap', 'V_dp')]
    """
    out = [(path, clause)]
    for slot, noun in clause.nouns():
        if noun.rc is not None:
            out += clause_paths(noun.rc, f"{path}.{slot}.{noun.rc_type}")
    return out


def noun_paths(clause: Clause, path: str = MATRIX) -> list[tuple[str, Noun]]:
    """Every noun of a tree with its path, in head-initial (preorder) order: a noun, then the nouns inside its relative clause.

    Parameters
    ----------
    clause : Clause
    path : str
        Path of ``clause`` itself.

    Returns
    -------
    list[tuple[str, Noun]]

    Examples
    --------
    >>> [p for p, _ in noun_paths(parse_skeleton("N [_ V N] V N"))]
    ['S.subj', 'S.subj.rc_sgap.obj', 'S.obj']
    """
    out = []
    for slot, noun in clause.nouns():
        out.append((f"{path}.{slot}", noun))
        if noun.rc is not None:
            out += noun_paths(noun.rc, f"{path}.{slot}.{noun.rc_type}")
    return out


def describe(clause: Clause) -> str:
    """The tree as one ``path:verb class`` entry per clause; the ``clause_path`` column of ``frames.csv``.

    Parameters
    ----------
    clause : Clause

    Returns
    -------
    str

    Examples
    --------
    >>> describe(parse_skeleton("N [_ V] V N"))
    'S:V_dp, S.subj.rc_sgap:V_in'
    """
    return ", ".join(f"{path}:{c.vclass}" for path, c in clause_paths(clause))


def skeleton(clause: Clause) -> str:
    """The tree written as its head-initial word order: ``N`` noun, ``V`` verb, ``_`` gap, ``[...]`` relative clause.

    Parameters
    ----------
    clause : Clause

    Returns
    -------
    str

    Examples
    --------
    >>> skeleton(Clause(V_DP, Noun(Clause(V_DP, None, Noun())), Noun()))
    'N [_ V N] V N'
    >>> skeleton(Clause(V_IN, Noun(Clause(V_DP, Noun(Clause(V_IN)), None))))
    'N [N [_ V] V _] V'
    """
    if clause.vclass == V_IN:
        return f"{_argument_skeleton(clause.subj)} V"
    return f"{_argument_skeleton(clause.subj)} V {_argument_skeleton(clause.obj)}"


def _argument_skeleton(noun: Noun | None) -> str:
    """The skeleton of one argument of a clause: ``_`` for a gap, ``N`` for a noun, ``N [...]`` with a relative clause.

    Parameters
    ----------
    noun : Noun or None

    Returns
    -------
    str

    Examples
    --------
    >>> _argument_skeleton(None), _argument_skeleton(Noun()), _argument_skeleton(Noun(Clause(V_IN)))
    ('_', 'N', 'N [_ V]')
    """
    if noun is None:
        return "_"
    return "N" if noun.rc is None else f"N [{skeleton(noun.rc)}]"


def parse_skeleton(text: str) -> Clause:
    """Rebuild a tree from its :func:`skeleton`.

    Parameters
    ----------
    text : str
        E.g. ``"N [_ V N] V N"``.

    Returns
    -------
    Clause

    Raises
    ------
    ValueError
        If ``text`` is not a well-formed skeleton.

    Examples
    --------
    >>> parse_skeleton("N V N") == Clause(V_DP, Noun(), Noun())
    True
    >>> tree = parse_skeleton("N [N [_ V N] V _] V"); skeleton(tree), tree.depth()
    ('N [N [_ V N] V _] V', 2)
    """
    symbols = text.replace("[", " [ ").replace("]", " ] ").split()
    clause, rest = _parse_clause(symbols)
    if rest:
        raise ValueError(f"trailing symbols {rest} in skeleton {text!r}")
    return clause


def _parse_clause(symbols: list[str]) -> tuple[Clause, list[str]]:
    """Parse one clause, ``argument V`` or ``argument V argument``, from the front of ``symbols``.

    Parameters
    ----------
    symbols : list[str]
        Remaining symbols: ``N``, ``V``, ``_``, ``[``, ``]``.

    Returns
    -------
    tuple[Clause, list[str]]
        The clause and the symbols after it.

    Examples
    --------
    >>> _parse_clause(["_", "V", "N", "]", "V"])
    (Clause(vclass='V_dp', subj=None, obj=Noun(rc=None)), [']', 'V'])
    """
    subj, rest = _parse_argument(symbols)
    if not rest or rest[0] != "V":
        raise ValueError(f"expected V at {rest}")
    rest = rest[1:]
    if not rest or rest[0] == "]":
        return Clause(V_IN, subj), rest
    obj, rest = _parse_argument(rest)
    return Clause(V_DP, subj, obj), rest


def _parse_argument(symbols: list[str]) -> tuple[Noun | None, list[str]]:
    """Parse one argument from the front of ``symbols``: a gap ``_``, or ``N`` with an optional ``[clause]``.

    Parameters
    ----------
    symbols : list[str]

    Returns
    -------
    tuple[Noun or None, list[str]]
        The noun (``None`` for a gap) and the symbols after it.

    Examples
    --------
    >>> _parse_argument(["N", "[", "_", "V", "]", "V"])
    (Noun(rc=Clause(vclass='V_in', subj=None, obj=None)), ['V'])
    """
    if not symbols or symbols[0] not in ("N", "_"):
        raise ValueError(f"expected N or _ at {symbols}")
    if symbols[0] == "_":
        return None, symbols[1:]
    if len(symbols) > 1 and symbols[1] == "[":
        rc, rest = _parse_clause(symbols[2:])
        if not rest or rest[0] != "]":
            raise ValueError(f"expected ] at {rest}")
        return Noun(rc), rest[1:]
    return Noun(), symbols[1:]
