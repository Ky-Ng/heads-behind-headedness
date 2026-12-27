"""Constants of Experiment 5: which clause does a verb close? Data only (``README.md`` is the design).

The question. The **adjective sentence** ``dog which angry cat chases vanishes`` and the **verb sentence**
``dog which hugs cat chases owl`` differ, up to the *shared verb* ``chases``, in one word only (the *swapped word*:
an adjective against a transitive verb). In the first ``chases`` closes the relative clause, in the second it is the
matrix verb. At which position and layer does the model decide which clause the shared verb closes?

A grid is one (seed, contrast, variant, direction, position offset): the residual stream of the counterfactual run
written into the original run at one head-initial position from 1 to the shared verb and one of five sites, scored
by M2 (head-final, primary: the swapped verb against the shared verb where the relative clause's noun has just been
written), M1 (head-initial, at the shared verb) and the control M0 (head-final: the noun against the adjective at the
first head-final word on which the two translations differ). The first design's M2, read between the relativizer and
the shared verb, is kept for the record as the *relativizer measurement*.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

N_PAIRS: int = 64
"""Sentence pairs per contrast and variant. Pair ``i`` uses the same words in every contrast and variant (``pairs.py``)."""

MIN_KEPT: int = 16
"""A grid with fewer pairs whose two sentences are both translated correctly is not reported: its statistics are NaN
and only its kept count is stated (``residualpatching.metrics.MIN_PAIRS``, Experiment 4's rule)."""

CARRIES: float = 0.5
"""A cell (site, position) *carries* when its mean normalized measurement over the kept pairs is at least this."""

PARTIAL: float = 0.2
"""A cell at or above this and below :data:`CARRIES` is *partial*."""

VERDICTS: tuple[str, ...] = ("carries", "partial", "none")
"""Verdict of a cell, from its mean: at least :data:`CARRIES`, at least :data:`PARTIAL`, below. A cell of a grid
that is not reported has :data:`NOT_REPORTED` instead."""

NOT_REPORTED: str = "not reported"
"""Verdict of every cell of a grid with fewer than :data:`MIN_KEPT` kept pairs, and of a measurement that the
contrast does not report."""

OFFSETS: tuple[int, ...] = (0, 50, 99)
"""Position offsets every grid is run at: the paper's evaluation offsets (``grammar.datasets.EVAL_OFFSETS``).
Offset 0 gives the verdict and the figures; 50 and 99 check that the result does not depend on absolute position."""

MAIN_OFFSET: int = 0
"""Offset of the figures and of the verdict."""

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
"""Training seeds of the paper's architecture (4 layers, 2 heads). Seed 42 is the paper's model."""

STEP: int = 75_000
"""Optimiser step of the checkpoint of every seed."""

BARE: str = "bare"
"""Variant without determiners."""

DET: str = "det"
"""Variant with a determiner on every noun outside the swapped clause, the same determiner for the same noun in
both sentences."""

VARIANTS: tuple[str, ...] = (BARE, DET)
"""Both prompt variants."""

VERB_INTO_ADJ: str = "verb_into_adj"
"""Direction whose counterfactual (the run patched from) is the verb sentence and whose original (the run patched
into) is the adjective sentence. A direction is named counterfactual first: ``X_into_Y`` copies X's sentence into Y's,
which is the original."""

ADJ_INTO_VERB: str = "adj_into_verb"
"""Direction whose counterfactual is the adjective sentence and whose original is the verb sentence."""

DIRECTIONS: tuple[str, ...] = (VERB_INTO_ADJ, ADJ_INTO_VERB)
"""Both directions, in the order of every summary and of the page's picker."""

HELD_OUT_CONTRASTS: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5")
"""The five contrasts of the first picker grid. In C1 to C3 at least one sentence is a held-out construction."""

TRAINED_CONTRASTS: tuple[str, ...] = ("C1-trained", "C2-trained", "C3-trained")
"""C1 to C3 with a matrix object after the shared verb, so that both sentences are constructions of the training
mixture: the second picker grid."""

CONTRAST_NAMES: tuple[str, ...] = (*HELD_OUT_CONTRASTS, *TRAINED_CONTRASTS)
"""The eight contrasts, in the order of ``contrasts.CONTRASTS``."""

M1_CONTRASTS: tuple[str, ...] = ("C1", "C2", "C3", *TRAINED_CONTRASTS)
"""Contrasts for which M1 is reported: after the shared verb a verb must follow in the adjective sentence and a
noun phrase in the verb sentence."""

M1_NOT_REPORTED: Mapping[str, str] = MappingProxyType({
    "C4": "a verb follows the shared verb in both sentences",
    "C5": "the verb sentence ends at the shared verb, and <sep> is not in the training loss",
})
"""Contrast -> why M1 is not reported for it."""

ROLES: tuple[str, ...] = ("original", "counterfactual", "other")
"""Role of the top prediction at the M2 position: the original's gold word, the counterfactual's gold word (its
rate is the *flip rate*), or another word. The gold word is the shared verb in the adjective sentence and the swapped
verb in the verb sentence. The order is the role axis of the grids."""

OTHER_TAGS: tuple[str, ...] = ("relativizer", "noun", "adjective", "other_verb", "absent", "no_role")
"""What a top prediction that is *another word* is in its pair, the first that applies: a relativizer of the original's
sentence (the relativizer of the relativizer measurement is one; a sentence with several relative clauses can have
both relativizers of the lexicon); the relative clause's noun; the adjective; another verb of the original's sentence;
a word absent from the original; or a word of the original without any of these roles (the sixth tag is an addition
to the five of the design: a determiner, another noun, ``<sep>``). The order is the tag axis of the grids."""

OTHER_MIN_SHARE: float = 0.05
"""The words of the role ``other`` are named for a cell only where that role is the top prediction of at least this
share of the kept pairs."""

OTHER_MAX_WORDS: int = 3
"""At most this many words are named per cell, the most frequent first."""

SITE_LABELS: tuple[str, ...] = ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3")
"""Row labels of the five patched sites, bottom to top (``residualpatching.hf_patch.site_names(4)``): the embedding
output and the output of each layer. The order is the site axis of the grids."""

FOLDER: Path = Path(__file__).resolve().parent
"""This experiment's folder."""

DESIGN: Path = FOLDER / "design"
"""Design figures, the aligned sentence tables and the unpatched check."""

RESULTS: Path = FOLDER / "results"
"""Outputs of the runners."""

VISUALIZATION: Path = RESULTS / "visualization"
"""The generated page over all runs (``index.html``)."""

README: Path = FOLDER / "README.md"
"""The design; ``design_figures.py`` writes the block between its two ``contrasts`` comment markers."""
