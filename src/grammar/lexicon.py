"""The lexicon shared by head-initial English and head-final Zapanese (paper Table 3). Data only.

Both languages use the same words; only the order differs. Number is marked by distinct tokens:
every noun and verb lists its singular and its plural form, nothing is derived by adding ``s``.
No word belongs to two classes. The probabilities are those of the Table 3 caption; they are the
per-slot rates ``lexicalise.py`` draws with, for the training stream and for every frozen
evaluation set alike.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from grammar.structure import V_DP, V_IN

NOUNS: tuple[tuple[str, str], ...] = (
    ("aardvark", "aardvarks"), ("bird", "birds"), ("cat", "cats"), ("dog", "dogs"),
    ("elephant", "elephants"), ("fox", "foxes"), ("goat", "goats"), ("horse", "horses"),
    ("iguana", "iguanas"), ("jaguar", "jaguars"), ("koala", "koalas"), ("lion", "lions"),
    ("mole", "moles"), ("newt", "newts"), ("owl", "owls"), ("pig", "pigs"),
    ("quail", "quails"), ("rabbit", "rabbits"), ("snake", "snakes"), ("tiger", "tigers"),
    ("urchin", "urchins"), ("vulture", "vultures"), ("wombat", "wombats"), ("xerus", "xeruses"),
    ("yak", "yaks"), ("zebra", "zebras"),
)
"""Table 3, class N: 26 nouns as ``(singular, plural)``, in the order of the table."""

V_IN_VERBS: tuple[tuple[str, str], ...] = (
    ("arrives", "arrive"), ("blinks", "blink"), ("crawls", "crawl"), ("dances", "dance"),
    ("exercises", "exercise"), ("flies", "fly"), ("giggles", "giggle"), ("hides", "hide"),
    ("itches", "itch"), ("jumps", "jump"), ("kneels", "kneel"), ("laughs", "laugh"),
    ("meditates", "meditate"), ("naps", "nap"), ("oversleeps", "oversleep"), ("pauses", "pause"),
    ("quivers", "quiver"), ("rests", "rest"), ("sleeps", "sleep"), ("tiptoes", "tiptoe"),
    ("unwinds", "unwind"), ("vanishes", "vanish"), ("waits", "wait"), ("wobbles", "wobble"),
    ("yawns", "yawn"), ("zooms", "zoom"),
)
"""Table 3, class V_in: 26 intransitive verbs as ``(form with a singular subject, form with a plural subject)``."""

V_DP_VERBS: tuple[tuple[str, str], ...] = (
    ("admires", "admire"), ("bites", "bite"), ("chases", "chase"), ("drags", "drag"),
    ("escorts", "escort"), ("follows", "follow"), ("grabs", "grab"), ("hugs", "hug"),
    ("ignores", "ignore"), ("joins", "join"), ("kicks", "kick"), ("lifts", "lift"),
    ("mocks", "mock"), ("nudges", "nudge"), ("observes", "observe"), ("pushes", "push"),
    ("questions", "question"), ("rescues", "rescue"), ("sees", "see"), ("touches", "touch"),
    ("upsets", "upset"), ("visits", "visit"), ("watches", "watch"), ("warns", "warn"),
    ("yanks", "yank"), ("zaps", "zap"),
)
"""Table 3, class V_dp: 26 transitive verbs as ``(form with a singular subject, form with a plural subject)``."""

VERBS: Mapping[str, tuple[tuple[str, str], ...]] = MappingProxyType({V_IN: V_IN_VERBS, V_DP: V_DP_VERBS})
"""Verb class -> its verbs (the two verb rows of Table 3). The two classes are disjoint."""

ADJECTIVES: tuple[str, ...] = (
    "angry", "big", "calm", "dark", "eager", "fancy", "gentle", "happy", "icy", "jolly",
    "kind", "lazy", "mean", "nice", "odd", "proud", "quiet", "rude", "shy", "tiny",
    "ugly", "vain", "wild", "weary", "young", "zany",
)
"""Table 3, class Adj: 26 adjectives. Adjectives do not inflect."""

ADVERBS: tuple[str, ...] = (
    "angrily", "boldly", "calmly", "daily", "eagerly", "firmly", "gently", "happily", "idly",
    "joyfully", "kindly", "lazily", "meekly", "nicely", "oddly", "proudly", "quietly", "rudely",
    "shyly", "tenderly", "urgently", "vainly", "wildly", "warmly", "yearly", "zealously",
)
"""Table 3, class Adv: 26 adverbs, placed after the verb in English and before it in Zapanese (Table 4)."""

SINGULAR: str = "sg"
"""Number value of a singular noun and of the verb agreeing with it (Table 3 caption)."""
PLURAL: str = "pl"
"""Number value of a plural noun and of the verb agreeing with it (Table 3 caption)."""

DETERMINERS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    SINGULAR: ("the", "this", "every"),
    PLURAL: ("the", "these", "those"),
})
"""Table 3, Det (sg) and Det (pl): three determiners per number, so that number cannot be read off the
determiner count. A determiner agrees in number with its noun; ``the`` serves both numbers."""

RELATIVIZERS: tuple[str, ...] = ("which", "who")
"""Table 3, class REL. Each relative clause draws one of the two uniformly, i.e. with probability 0.5 each
(Table 3 caption); the drawn word appears on both sides. ``which`` is first, and is the relativizer of the
bare example of every frame in ``frames.csv``."""

P_PLURAL: float = 0.5
"""Table 3 caption: each noun is plural with probability 0.5."""
P_DETERMINER: float = 0.75
"""Table 3 caption: each noun takes a determiner agreeing in number with probability 0.75 (uniform over the three)."""
P_ADJECTIVE: float = 0.5
"""Table 3 caption: each noun takes an adjective with probability 0.5."""
P_ADVERB: float = 0.5
"""Table 3 caption: each verb takes an adverb with probability 0.5."""
