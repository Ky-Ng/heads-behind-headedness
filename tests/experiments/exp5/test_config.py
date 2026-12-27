"""Every constant of Experiment 5 (``config``), asserted literally, and its consistency with the README and the library."""

from __future__ import annotations

from experiments.exp5 import config
from experiments.exp5.contrasts import CONTRASTS
from grammar.datasets import EVAL_OFFSETS
from residualpatching.hf_patch import site_names
from residualpatching.metrics import MIN_PAIRS


def test_size_and_cutoffs():
    assert (config.N_PAIRS, config.MIN_KEPT, config.CARRIES, config.PARTIAL) == (64, 16, 0.5, 0.2)
    assert config.MIN_KEPT == MIN_PAIRS  # Experiment 4's rule
    assert config.VERDICTS == ("carries", "partial", "none") and config.NOT_REPORTED == "not reported"


def test_runs():
    assert config.OFFSETS == (0, 50, 99) == EVAL_OFFSETS and config.MAIN_OFFSET == 0
    assert config.SEEDS == (42, 43, 44, 45, 46) and config.STEP == 75_000
    assert config.VARIANTS == ("bare", "det") == (config.BARE, config.DET)
    assert config.DIRECTIONS == ("verb_into_adj", "adj_into_verb") == (config.VERB_INTO_ADJ, config.ADJ_INTO_VERB)
    assert config.SITE_LABELS == tuple(site_names(4))
    assert config.ROLES == ("original", "counterfactual", "other")


def test_other_words():
    """What the summaries say about a top prediction that is neither sentence's gold word."""
    assert config.OTHER_TAGS == ("relativizer", "noun", "adjective", "other_verb", "absent", "no_role")
    assert (config.OTHER_MIN_SHARE, config.OTHER_MAX_WORDS) == (0.05, 3)


def test_contrasts():
    assert config.CONTRAST_NAMES == ("C1", "C2", "C3", "C4", "C5", "C1-trained", "C2-trained", "C3-trained")
    assert config.CONTRAST_NAMES == config.HELD_OUT_CONTRASTS + config.TRAINED_CONTRASTS == tuple(c.name for c in CONTRASTS)
    assert config.M1_CONTRASTS == ("C1", "C2", "C3", "C1-trained", "C2-trained", "C3-trained")
    assert set(config.M1_NOT_REPORTED) == set(config.CONTRAST_NAMES) - set(config.M1_CONTRASTS) == {"C4", "C5"}


def test_paths():
    assert config.FOLDER.name == "exp5" and config.README == config.FOLDER / "README.md" and config.README.is_file()
    assert config.DESIGN == config.FOLDER / "design" and config.RESULTS == config.FOLDER / "results"
    assert config.VISUALIZATION == config.RESULTS / "visualization"


def test_readme_states_the_constants():
    """The README's "Prompts" and "Measurements" sections state the size, the offsets, the seeds and the cut-offs."""
    readme = config.README.read_text()
    for text in ("64 per contrast and variant", "0, 50 and 99", "42 to 46, step 75,000", "fewer than 16 kept pairs",
                 "at least 0.5 and is *partial* when it is at least 0.2", "`verb_into_adj`", "`adj_into_verb`",
                 "at most three", "at least 5% of the kept pairs"):
        assert text in readme, text
