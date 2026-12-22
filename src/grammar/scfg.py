"""
Synchronous context free grammar engine
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class NT:
    """
    Non-terminal symbol
    """
    category: str

    # helps to differentiate if a right hand side
    # rule produces two symbols with same category
    index: int


Symbol = str | NT  # str are terminal symbols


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

    name: str = "" # Metadata e.g. "rc_sgap" which is a relative clause with subject gap
    head: int | None = None # index of the non-terminal head, used for get_dependency_parse in Derivation

@dataclass(frozen=True)
class Derivation:
    """
    Pushing the rule crank one step, a specific instance of a Rule filled with real words (or NTs)

    E.g. a Rule could be `VP -> (V NP, NP V)`
    the derivation is "complete" when the Rule's `src` and `target` are filled only with strings and no non-terminals
    """
    rule: Rule
    children: dict[int, "Derivation"]

    def is_complete(self) -> bool:
        """
        In a derivation's `src` and `tgt`, the tuple can contain
        1) only terminals (e.g. Rule("V", "chases", "oikakeru")

        Returns true if the `Derivation` contains only terminal leaves in children
        """


class SCFG:
    def __init__(self, rules: list[Rule], start: str) -> None:
        raise NotImplementedError
