"""The constants of Experiment 2 (Sec 5), asserted literally.

The token ids of the three sentences of Fig 7 are those the research repository fed to the model for the paper's
panels: its three one-off scripts (``dog_this_cat.py``, ``cat_snake_fox.py``, ``dog_birds_cat.py``, entry F038) were
run with its own interpreter and the encoded sequences dumped.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from experiments.exp2anchortokenhead import config
from experiments.exp2anchortokenhead.config import FIG7A, FIG7B, FIG7C, FIG7_PANELS, Fig7Panel
from grammar.constructions import TRAIN
from grammar.frames import frame
from grammar.lexicalise import Lexicalisation, NounSlot, VerbSlot
from grammar.linearise import realise
from grammar.structure import describe
from grammar.vocab import VOCAB, sequence

FIG7_SENTENCES = {
    # panel name -> (head-initial, head-final, token ids of the research repository for <bos> head-initial <sep> head-final)
    "fig7a_dog_this_cat": ("the dog chases this cat", "the dog this cat chases",
                           [1, 196, 39, 28, 200, 25, 2, 196, 39, 200, 25, 28]),
    "fig7b_cat_snake_fox": ("cat which drags snake who observes fox vanishes", "fox observes who snake drags which cat vanishes",
                            [1, 25, 237, 42, 192, 240, 145, 62, 222, 2, 62, 145, 240, 192, 42, 237, 25, 222]),
    "fig7c_dog_birds_cat": ("the dog which birds who fly see chases this cat", "the fly who birds see which dog this cat chases",
                            [1, 196, 39, 237, 17, 240, 59, 186, 28, 200, 25, 2, 196, 59, 240, 17, 186, 237, 39, 200, 25, 28]),
}


def test_the_head():
    assert (config.LAYER, config.HEAD) == (1, 0)


def test_the_six_anchor_tokens_in_the_papers_order():
    assert config.ANCHOR_CLASSES == ("<bos>", "matrix verb", "matrix subject relativizer 1", "matrix subject relativizer 2",
                                     "matrix object relativizer 1", "matrix object relativizer 2")
    assert config.ANCHOR_CLASSES == (config.BOS_ANCHOR, config.MATRIX_VERB_ANCHOR, config.SUBJECT_RELATIVIZER_1,
                                     config.SUBJECT_RELATIVIZER_2, config.OBJECT_RELATIVIZER_1, config.OBJECT_RELATIVIZER_2)


def test_fig7_panels():
    assert FIG7_PANELS == (FIG7A, FIG7B, FIG7C)
    assert [panel.name for panel in FIG7_PANELS] == ["fig7a_dog_this_cat", "fig7b_cat_snake_fox", "fig7c_dog_birds_cat"]
    assert [panel.frame_id for panel in FIG7_PANELS] == ["F002", "F031", "F038"]
    assert [panel.panel_gap for panel in FIG7_PANELS] == [0.24, 0.12, 0.12]
    assert all(isinstance(panel, Fig7Panel) for panel in FIG7_PANELS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        FIG7A.frame_id = "F006"


def test_fig7_lexicalisations():
    assert FIG7A.lexicalisation == Lexicalisation(
        {"S.subj": NounSlot(lemma="dog", number="sg", det="the", adj=None, rel=None),
         "S.obj": NounSlot(lemma="cat", number="sg", det="this", adj=None, rel=None)},
        {"S": VerbSlot(lemma="chases", adv=None, controller="S.subj")})
    assert FIG7B.lexicalisation == Lexicalisation(
        {"S.subj": NounSlot("cat", "sg", None, None, "which"), "S.subj.rc_sgap.obj": NounSlot("snake", "sg", None, None, "who"),
         "S.subj.rc_sgap.obj.rc_sgap.obj": NounSlot("fox", "sg", None, None, None)},
        {"S": VerbSlot("vanishes", None, "S.subj"), "S.subj.rc_sgap": VerbSlot("drags", None, "S.subj"),
         "S.subj.rc_sgap.obj.rc_sgap": VerbSlot("observes", None, "S.subj.rc_sgap.obj")})
    assert FIG7C.lexicalisation == Lexicalisation(
        {"S.subj": NounSlot("dog", "sg", "the", None, "which"), "S.subj.rc_ogap.subj": NounSlot("bird", "pl", None, None, "who"),
         "S.obj": NounSlot("cat", "sg", "this", None, None)},
        {"S": VerbSlot("chases", None, "S.subj"), "S.subj.rc_ogap": VerbSlot("sees", None, "S.subj.rc_ogap.subj"),
         "S.subj.rc_ogap.subj.rc_sgap": VerbSlot("flies", None, "S.subj.rc_ogap.subj")})


@pytest.mark.parametrize("panel", FIG7_PANELS, ids=lambda panel: panel.name)
def test_fig7_sentence_and_token_ids(panel):
    head_initial, head_final, ids = FIG7_SENTENCES[panel.name]
    pair = realise(frame(panel.frame_id).clause, panel.lexicalisation)
    assert pair.strings() == (head_initial, head_final)
    assert VOCAB.encode(sequence(pair.head_initial, pair.head_final)) == ids
    assert None not in pair.head_initial and sorted(pair.head_initial) == sorted(pair.head_final)  # every slot has a word


def test_fig7_frames():
    f002, f031, f038 = (frame(panel.frame_id) for panel in FIG7_PANELS)
    assert (f002.construction, f002.split) == ((0, 0), TRAIN)
    assert describe(f002.clause) == "S:V_dp"
    assert (f031.construction, f031.split) == ((2, None), TRAIN)  # intransitive, two relative clauses at the subject
    assert describe(f031.clause) == "S:V_in, S.subj.rc_sgap:V_dp, S.subj.rc_sgap.obj.rc_sgap:V_dp"
    assert (f038.construction, f038.split) == ((2, 0), "subj2_obj0")  # held out from training
    assert describe(f038.clause) == "S:V_dp, S.subj.rc_ogap:V_dp, S.subj.rc_ogap.subj.rc_sgap:V_in"


def test_sentences():
    assert dict(config.SKELETONS) == {"bare": (0.0, 0.0, 0.0), "det": (1.0, 0.0, 0.0), "adj": (0.0, 1.0, 0.0),
                                      "adv": (0.0, 0.0, 1.0), "full": (1.0, 1.0, 1.0)}
    assert config.SEED_TEMPLATE.format(frame_id="F031", skeleton="bare", index=7) == "anchor-head-function:F031:bare:0.0:0:7"
    assert config.MAX_DRAWS == 10_000


def test_replacement_experiments():
    assert (config.REPLACEMENT_SKELETON, config.N_RECIPIENTS, config.N_DONORS) == ("bare", 64, 32)
    assert 24 * config.N_RECIPIENTS == 1536 and 86 * config.N_RECIPIENTS == 5504  # Sec 5: "1,536 held out frames"


def test_swap_experiment():
    subject = ("matrix subject relativizer 1", "matrix subject relativizer 2")
    stacked_object = ("matrix object relativizer 1", "matrix object relativizer 2")
    across = ("matrix subject relativizer 1", "matrix object relativizer 1")
    assert dict(config.SWAP_FRAMES) == {"F031": subject, "F032": subject, "F033": subject, "F034": subject, "F039": subject,
                                        "F047": stacked_object, "F049": stacked_object, "F017": across, "F125": across}
    assert list(config.SWAP_FRAMES) == ["F031", "F032", "F033", "F034", "F039", "F047", "F049", "F017", "F125"]
    assert config.SWAP_SKELETONS == ("bare", "det", "adj", "adv", "full")
    assert config.SWAP_OFFSETS == (0, 1, 10, 37, 80)
    assert config.N_SWAP_SENTENCES == 128
    assert config.SWAP_CONDITIONS == ("swap", "same class", "random")
    assert config.RANDOM_SEED == 11


def test_swap_frames_by_construction_and_split():
    got = {frame_id: (frame(frame_id).construction, frame(frame_id).trained) for frame_id in config.SWAP_FRAMES}
    assert got == {"F031": ((2, None), True), "F032": ((2, None), True), "F033": ((2, None), True), "F034": ((2, None), True),
                   "F039": ((2, 0), False), "F047": ((0, 2), True), "F049": ((0, 2), True), "F017": ((1, 1), False),
                   "F125": ((2, 2), True)}


def test_fig8_sentence():
    assert config.FIG8_FRAME == "F031"
    assert " ".join(config.FIG8_SENTENCE) == "cat which drags snake who observes fox vanishes"
    # Fig 8 uses the sentence of Fig 7b
    assert FIG7B.frame_id == config.FIG8_FRAME
    assert realise(frame(FIG7B.frame_id).clause, FIG7B.lexicalisation).head_initial == config.FIG8_SENTENCE


def test_paths_are_inside_the_experiment_folder():
    folder = Path(config.__file__).resolve().parent
    assert (config.FOLDER, config.RESULTS, config.ARTIFACTS) == (folder, folder / "results", folder / "artifacts")
    assert config.BANK_FILE == "donor_bank.npz"
    assert folder.name == "exp2anchortokenhead"
