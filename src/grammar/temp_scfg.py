"""
Synchronous context free grammar engine

Vocabulary (after Chiang, "An Introduction to Synchronous Grammars"):

- A `Rule` is one production `lhs -> <src, tgt>`. It belongs to the grammar
  and holds for every sentence.
- A `Derivation` is a tree of rule applications that builds one particular
  sentence pair. Each node is a `Rule` plus the sub-derivations that fill its
  nonterminal slots. A node whose slots are not all filled is a *frame*.
- An `SCFG` is the set of rules. It is the only class that chooses rules
  (`fill`, `sample`, `enumerate`); a `Derivation` only reads itself.
"""

from __future__ import annotations

import itertools
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterator


# --------------------------------------------------------------------------- #
# Symbols and rules
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, order=True)
class NT:
    """
    Non-terminal symbol
    """

    category: str

    # helps to differentiate if a right hand side
    # rule produces two symbols with same category.
    # The index is an identity tag: the NT with index i on the `src` side
    # and the NT with index i on the `tgt` side are the *same* slot.
    index: int


Symbol = str | NT  # str are terminal symbols


def nts(rhs: tuple[Symbol, ...]) -> list[NT]:
    """The nonterminals of one right-hand side, in order."""
    return [s for s in rhs if isinstance(s, NT)]


@dataclass(frozen=True)
class Rule:
    """
    a rule is the following mapping
    ```
    lhs -> (src, tgt)
    ```
    defined abstractly in terms of the grammar
    """

    lhs: str
    src: tuple[Symbol, ...]
    tgt: tuple[Symbol, ...]

    name: str = ""  # Metadata e.g. "rc_sgap" which is a relative clause with subject gap
    head: int | None = None  # index of the non-terminal head, used for dependencies in Derivation

    def __post_init__(self) -> None:
        """
        Verify that the NTs of `src` and `tgt` are linked one-to-one and
        that linked NTs share a category (Chiang p.2).
        """
        src_nts, tgt_nts = nts(self.src), nts(self.tgt)

        # Each index names one slot, so it may appear at most once per side.
        indices = [n.index for n in src_nts]
        if len(set(indices)) != len(indices):
            raise ValueError(f"{self.lhs}: duplicate NT index in {self.src}")

        # Same multiset of (category, index) on both sides = a bijection
        # that respects categories.
        if sorted(src_nts) != sorted(tgt_nts):
            raise ValueError(
                f"{self.lhs}: NTs of src {self.src} and tgt {self.tgt} are not linked one-to-one"
            )

        if self.head is not None and self.head not in indices:
            raise ValueError(f"{self.lhs}: head index {self.head} is not an NT of {self.src}")

    @property
    def is_lexical(self) -> bool:
        """True if the rule rewrites to terminals only (no slots to fill)."""
        return not nts(self.src)

    def __str__(self) -> str:
        def fmt(rhs: tuple[Symbol, ...]) -> str:
            parts = [f"{s.category}[{s.index}]" if isinstance(s, NT) else s for s in rhs]
            return " ".join(parts) or "ε"

        return f"{self.lhs} -> <{fmt(self.src)}, {fmt(self.tgt)}>"


# --------------------------------------------------------------------------- #
# Derivations
# --------------------------------------------------------------------------- #

# A constituency tree: (label, children), where a child is a tree or a word.
Tree = tuple[str, list["Tree | str"]]


@dataclass(frozen=True)
class Derivation:
    """
    Pushing the rule crank one step, a specific instance of a Rule filled with real words (or NTs)

    E.g. a Rule could be `VP -> (V NP, NP V)`
    the derivation is "complete" when the Rule's `src` and `target` are filled only with strings and no non-terminals

    `children` maps an NT index of `rule` to the sub-derivation that fills
    that slot. A missing index means the slot is still open.
    """

    rule: Rule
    children: dict[int, "Derivation"] = field(default_factory=dict)

    def __post_init__(self) -> None:
        slots = {n.index: n.category for n in nts(self.rule.src)}
        for index, child in self.children.items():
            if index not in slots:
                raise ValueError(f"{self.rule}: no NT with index {index}")
            if child.rule.lhs != slots[index]:
                raise ValueError(
                    f"{self.rule}: slot {index} wants {slots[index]}, got {child.rule.lhs}"
                )

    # ---- structure ------------------------------------------------------- #

    def open_slots(self) -> list[NT]:
        """The NTs of this node's rule that have no child yet (this node only)."""
        return [n for n in nts(self.rule.src) if n.index not in self.children]

    def is_complete(self) -> bool:
        """
        In a derivation's `src` and `tgt`, the tuple can contain
        1) only terminals (e.g. Rule("V", "chases", "oikakeru")

        Returns true if the `Derivation` contains only terminal leaves in children
        """
        return not self.open_slots() and all(c.is_complete() for c in self.children.values())

    def nodes(self, path: tuple[int, ...] = ()) -> Iterator[tuple[tuple[int, ...], "Derivation"]]:
        """
        Every node of the tree, pre-order, with its path: the sequence of
        NT indices followed from the root. The root's path is ().
        """
        yield path, self
        for index, child in self.children.items():
            yield from child.nodes(path + (index,))

    def depth(self) -> int:
        """Longest root-to-leaf path, counted in rule applications below the root."""
        return 1 + max((c.depth() for c in self.children.values()), default=-1)

    # ---- the two sides --------------------------------------------------- #

    def _rhs(self, side: str) -> tuple[Symbol, ...]:
        if side == "src":
            return self.rule.src
        if side == "tgt":
            return self.rule.tgt
        raise ValueError(f"side must be 'src' or 'tgt', got {side!r}")

    def _yield(self, side: str) -> list[str]:
        out: list[str] = []
        for sym in self._rhs(side):
            if isinstance(sym, NT):
                child = self.children.get(sym.index)
                # An open slot prints as its category, so frames are readable.
                out.extend(child._yield(side) if child else [sym.category])
            else:
                out.append(sym)
        return out

    def src_yield(self) -> list[str]:
        """Words of the source sentence, left to right."""
        return self._yield("src")

    def tgt_yield(self) -> list[str]:
        """Words of the target sentence, left to right."""
        return self._yield("tgt")

    def _tree(self, side: str) -> Tree:
        kids: list[Tree | str] = []
        for sym in self._rhs(side):
            if isinstance(sym, NT):
                child = self.children.get(sym.index)
                kids.append(child._tree(side) if child else (sym.category, []))
            else:
                kids.append(sym)
        return (self.rule.lhs, kids)

    def src_tree(self) -> Tree:
        return self._tree("src")

    def tgt_tree(self) -> Tree:
        return self._tree("tgt")

    # ---- alignment ------------------------------------------------------- #

    def _spans(self, side: str, start: int, out: dict[int, tuple[int, int]]) -> int:
        """
        Record the [start, end) token span of every node on one side, keyed by
        id(node). Returns the end position. Open slots count as one token.
        """
        pos = start
        for sym in self._rhs(side):
            if isinstance(sym, NT):
                child = self.children.get(sym.index)
                pos = child._spans(side, pos, out) if child else pos + 1
            else:
                pos += 1
        out[id(self)] = (start, pos)
        return pos

    def alignment(self) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
        """
        (category, src_span, tgt_span) for every node, pre-order. Spans are
        [start, end) over the tokens of the respective yield. The grammar
        only aligns constituents, so this is the alignment it guarantees;
        one-word constituents give word alignment as a special case.
        """
        src: dict[int, tuple[int, int]] = {}
        tgt: dict[int, tuple[int, int]] = {}
        self._spans("src", 0, src)
        self._spans("tgt", 0, tgt)
        return [(node.rule.lhs, src[id(node)], tgt[id(node)]) for _, node in self.nodes()]

    # ---- dependencies ---------------------------------------------------- #

    def _head_position(self, side: str, spans: dict[int, tuple[int, int]]) -> int:
        """
        Token position of this node's lexical head on one side. A rule with
        `head` set delegates to that child; a rule without `head` uses its
        first terminal (so a lexical rule heads itself).
        """
        if self.rule.head is not None and self.rule.head in self.children:
            return self.children[self.rule.head]._head_position(side, spans)
        start, _ = spans[id(self)]
        pos = start
        for sym in self._rhs(side):
            if isinstance(sym, NT):
                child = self.children.get(sym.index)
                pos = spans[id(child)][1] if child else pos + 1
            else:
                return pos
        return start  # no terminal of its own: fall back to the span start

    def dependencies(self, side: str) -> list[tuple[int, int]]:
        """
        (head_position, dependent_position) arcs over the tokens of one side.
        At each node, every NT child other than the head, and every terminal
        other than the lexical head itself, depends on the node's lexical head.
        Nodes whose rule has NT children but no `head` contribute no arcs.
        """
        spans: dict[int, tuple[int, int]] = {}
        self._spans(side, 0, spans)
        arcs: list[tuple[int, int]] = []
        for _, node in self.nodes():
            rule = node.rule
            if rule.head is None and not rule.is_lexical:
                continue
            h = node._head_position(side, spans)
            pos = spans[id(node)][0]
            for sym in node._rhs(side):
                if isinstance(sym, NT):
                    child = node.children.get(sym.index)
                    if child is None:
                        pos += 1
                        continue
                    if sym.index != rule.head:
                        arcs.append((h, child._head_position(side, spans)))
                    pos = spans[id(child)][1]
                else:
                    if pos != h:
                        arcs.append((h, pos))
                    pos += 1
        return arcs

    def get_dependency_parse(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """
        Returns the dependency arcs of the source and target sentences.
        """
        return self.dependencies("src"), self.dependencies("tgt")

    def __str__(self) -> str:
        return f"<{' '.join(self.src_yield())} | {' '.join(self.tgt_yield())}>"


# --------------------------------------------------------------------------- #
# The grammar
# --------------------------------------------------------------------------- #


class SCFG:
    """
    A set of rules indexed by left-hand side. Everything that *chooses* a
    rule lives here; a `Derivation` never does.
    """

    def __init__(self, rules: list[Rule], start: str) -> None:
        self.rules = list(rules)
        self.start = start
        self._by_lhs: dict[str, list[Rule]] = defaultdict(list)
        for r in self.rules:
            self._by_lhs[r.lhs].append(r)

        if start not in self._by_lhs:
            raise ValueError(f"start symbol {start!r} has no rules")
        for r in self.rules:
            for n in nts(r.src):
                if n.category not in self._by_lhs:
                    raise ValueError(f"{r}: no rules for category {n.category!r}")

    def rules_for(self, lhs: str) -> list[Rule]:
        return self._by_lhs[lhs]

    # ---- random generation ----------------------------------------------- #

    def _choose(self, category: str, rng: random.Random, depth: int) -> Rule:
        """
        Pick a rule for `category`. Once `depth` is used up, prefer lexical
        rules so that recursion terminates (if the category has any).
        """
        candidates = self.rules_for(category)
        if depth <= 0:
            lexical = [r for r in candidates if r.is_lexical]
            if lexical:
                candidates = lexical
        return rng.choice(candidates)

    def fill(self, frame: Derivation, rng: random.Random, max_depth: int = 8) -> Derivation:
        """
        Complete a frame: every open slot, at this node and below, gets a
        randomly chosen rule, recursively, until the derivation is complete.
        Returns a new Derivation; `frame` is left untouched.
        """
        children = dict(frame.children)
        for slot in frame.open_slots():
            children[slot.index] = Derivation(self._choose(slot.category, rng, max_depth))
        children = {i: self.fill(c, rng, max_depth - 1) for i, c in children.items()}
        return Derivation(frame.rule, children)

    def sample(self, rng: random.Random, max_depth: int = 8) -> Derivation:
        """One random complete derivation from the start symbol."""
        root = Derivation(self._choose(self.start, rng, max_depth))
        return self.fill(root, rng, max_depth)

    # ---- exhaustive generation ------------------------------------------- #

    def enumerate(
        self, expand: set[str], max_depth: int, lhs: str | None = None
    ) -> Iterator[Derivation]:
        """
        Every derivation of `lhs` (default: the start symbol) in which only
        the categories in `expand` are rewritten; other NTs stay open. This is
        how frames are produced: expand the structural categories, leave the
        lexical ones for `fill`. `max_depth` bounds recursion.
        """
        lhs = self.start if lhs is None else lhs
        for rule in self.rules_for(lhs):
            slots = [n for n in nts(rule.src) if n.category in expand]
            if max_depth <= 0 and slots:
                continue
            options = [list(self.enumerate(expand, max_depth - 1, n.category)) for n in slots]
            for combo in itertools.product(*options):
                yield Derivation(rule, {n.index: d for n, d in zip(slots, combo)})
