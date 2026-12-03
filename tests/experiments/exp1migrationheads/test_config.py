"""Every constant of Experiment 1 (``config``), asserted literally, and its consistency with the grammar and the library."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from experiments.exp1migrationheads import config
from experiments.exp1migrationheads.config import Line, Panel
from grammar.constructions import INTRANSITIVE_CONSTRUCTIONS, TRANSITIVE_CONSTRUCTIONS
from grammar.frames import FRAMES, frame
from grammar.lexicalise import Lexicalisation, NounSlot, VerbSlot
from grammar.structure import skeleton
from grammar.vocab import VOCAB
from residualpatching.counterfactuals import SKELETONS, pairs_for_frame
from residualpatching.heads import HEAD_SETS
from residualpatching.patch import pair_fields
from residualpatching.sites import PARTS_OF_SPEECH


def test_stimuli():
    assert config.N_PAIRS == 32
    assert config.FRAMES == ("F002", "F009", "F045", "F006", "F012", "F053", "F037", "F061", "F101", "F001", "F003", "F029")
    assert (config.FIG4_SKELETON, config.FIG6_SKELETON, config.FULL_SKELETON) == ("det", "det", "full")
    assert {config.FIG4_SKELETON, config.FULL_SKELETON} == set(SKELETONS)


def test_frames_are_the_shortest_frame_of_every_construction():
    """Nine transitive constructions in the order (0,0) .. (2,2), then the three intransitive degrees."""
    constructions = (*TRANSITIVE_CONSTRUCTIONS, *INTRANSITIVE_CONSTRUCTIONS)
    shortest = tuple(min((f for f in FRAMES if f.construction == c), key=lambda f: (f.longest_sequence, f.frame_id)).frame_id
                     for c in constructions)
    assert config.FRAMES == shortest
    assert [frame(frame_id).construction for frame_id in config.FRAMES] == list(constructions)
    held_out = [frame_id for frame_id in config.FRAMES if not frame(frame_id).trained]
    assert held_out == ["F009", "F006", "F012", "F037", "F003"]


def test_fig4_examples():
    assert isinstance(config.FIG4_EXAMPLES, MappingProxyType) and list(config.FIG4_EXAMPLES) == ["F002", "F006"]
    assert config.FIG4_EXAMPLES["F002"] == (
        Lexicalisation({"S.subj": NounSlot("dog", "sg", "the", None), "S.obj": NounSlot("cat", "sg", "this", None)},
                       {"S": VerbSlot("chases", None, "S.subj")}),
        Lexicalisation({"S.subj": NounSlot("bird", "sg", "every", None), "S.obj": NounSlot("owl", "pl", "those", None)},
                       {"S": VerbSlot("hugs", None, "S.subj")}))
    assert config.FIG4_EXAMPLES["F006"] == (
        Lexicalisation({"S.subj": NounSlot("dog", "sg", "the", None, "which"), "S.obj": NounSlot("cat", "sg", "this", None)},
                       {"S": VerbSlot("chases", None, "S.subj"), "S.subj.rc_sgap": VerbSlot("jumps", None, "S.subj")}),
        Lexicalisation({"S.subj": NounSlot("bird", "sg", "every", None, "who"), "S.obj": NounSlot("owl", "pl", "those", None)},
                       {"S": VerbSlot("hugs", None, "S.subj"), "S.subj.rc_sgap": VerbSlot("sleeps", None, "S.subj")}))


def test_fig4_panels():
    assert config.FIG4_PANELS == (
        Panel("fig4a_determiner", "F002", 8, "Head-Final Determiner", 3),
        Panel("fig4b_relativizer", "F006", 10, "Head-Final Relativizer", 2),
        Panel("fig4c_verb", "F002", 10, "Head-Final Matrix Verb", 2),
        Panel("fig4d_noun", "F002", 9, "Head-Final Noun", 2),
    )
    assert config.FIG4_TITLE == 'Residual Stream Patching: Predict {predicted} "{counterfactual}" vs. "{original}"'
    with pytest.raises(AttributeError):
        config.FIG4_PANELS[0].frame_id = "F006"  # frozen


@pytest.mark.parametrize("panel, part_of_speech, source",
                         list(zip(config.FIG4_PANELS, ("determiner", "relativizer", "verb", "noun"), (4, 3, 3, 5))))
def test_fig4_panel_positions_predict_what_the_panel_says(panel, part_of_speech, source):
    """The prediction position of each panel predicts the named part of speech, from the documented source position."""
    stimuli = pair_fields(pairs_for_frame(panel.frame_id, config.FIG4_SKELETON, 1))
    k = stimuli["prediction_positions"].index(panel.prediction_position)
    assert stimuli["parts_of_speech"][k] == part_of_speech and stimuli["source_positions"][k] == source
    assert panel.name.endswith(part_of_speech)
    assert frame("F002").trained and not frame("F006").trained


def test_table2_constants():
    assert config.MIGRATION_LAYERS == (2, 3)
    assert list(config.TABLE2_ROWS.items()) == [("relativizer", "Relativizer"), ("determiner", "Determiner"), ("noun", "Noun"),
                                                ("adjective", "Adjective"), ("verb", "Verb"), ("adverb", "Adverb")]
    assert set(config.TABLE2_ROWS) == set(PARTS_OF_SPEECH.values())
    assert list(config.HEAD_SET_TITLES.items()) == [("h0", "Head 0"), ("h1", "Head 1"), ("both", "Both")]
    assert list(config.HEAD_SET_TITLES) == list(HEAD_SETS)  # the order of the head-set axis of the patching results
    assert config.BOLD_ABOVE == 0.5


def test_fig6_constants():
    assert (config.FIG6_FRAME, config.FIG6_PANELS, config.FIG6_TITLE) == ("F007", (3, 2), "Migration Head Ensemble Dynamics")
    assert skeleton(frame("F007").clause) == "N [_ V N] V N" and frame("F007").construction == (1, 0) and not frame("F007").trained
    assert "F007" not in config.FRAMES
    assert config.FIG6_ORIGINAL == ("the", "dog", "who", "admires", "every", "bird", "chases", "this", "cat")
    assert config.FIG6_COUNTERFACTUAL == ("this", "mouse", "which", "hugs", "the", "owl", "pursues", "every", "fox")
    assert dict(config.WORD_CLASSES) == {"determiner": ("Determiner", "#dbe9fb"), "relativizer": ("Relativizer", "#fde3c8"),
                                         "content": ("Content word", "#d9f0e3")}
    assert list(config.LINES.items()) == [("both", Line("Both heads", "-", None, 2.0, "white")), ("h0", Line("Head 0", ":", "o", 1.4, "black")),
                                          ("h1", Line("Head 1", ":", "s", 1.4, "white"))]
    assert set(config.LINES) == set(HEAD_SETS)
    assert config.LINE_SHIFT == 0.08
    assert (config.FIG6_SIZE, config.FIG6_Y_LIMITS, config.FIG6_Y_TICKS) == ((6.5, 5.5), (-0.15, 1.12), (0.0, 0.5, 1.0))
    assert dict(config.FIG6_FONT_SIZES) == {"title": 10, "subtitle": 8, "legend": 7, "x_ticks": 7, "y_ticks": 8, "axis_label": 10,
                                            "row_names": 7, "layer": 8}


def test_fig6_example_words():
    """The original example is a sentence of the grammar; the counterfactual has two words the grammar lacks."""
    assert all(word in VOCAB.tokens for word in config.FIG6_ORIGINAL)
    assert [word for word in config.FIG6_COUNTERFACTUAL if word not in VOCAB.tokens] == ["mouse", "pursues"]
    assert len(config.FIG6_ORIGINAL) == len(config.FIG6_COUNTERFACTUAL) == 9
    stimuli = pair_fields(pairs_for_frame(config.FIG6_FRAME, config.FIG6_SKELETON, 1))
    assert len(stimuli["prediction_positions"]) == 9


def test_paths():
    assert config.FOLDER.name == "exp1migrationheads" and config.FOLDER.parent.name == "experiments"
    assert config.RESULTS == config.FOLDER / "results"
