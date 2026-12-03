"""Sites and positions (``residualpatching.sites``): hook names, row labels, and the layout of the paper's frames."""

from __future__ import annotations

import pytest

from grammar.frames import frame
from grammar.lexicalise import bare_example
from grammar.linearise import realise
from grammar.vocab import sequence
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.hf_patch import site_names
from residualpatching.sites import (
    EMBEDDING_SITE, PARTS_OF_SPEECH, predicted_parts_of_speech, prediction_positions, residual_sites, source_positions,
)


def test_constants():
    assert EMBEDDING_SITE == "blocks.0.hook_resid_pre"
    assert dict(PARTS_OF_SPEECH) == {"DET": "determiner", "ADJ": "adjective", "N": "noun", "REL": "relativizer", "V": "verb", "ADV": "adverb"}


def test_sites_are_the_rows_of_fig_4():
    """Embedding, then the stream after each layer (Sec 4.1, footnote 3); layers counted from 0."""
    assert residual_sites(4) == ("blocks.0.hook_resid_pre", "blocks.0.hook_resid_post", "blocks.1.hook_resid_post",
                                 "blocks.2.hook_resid_post", "blocks.3.hook_resid_post")
    # the row labels, shared with the figures of the large model, are aligned with the sites
    assert dict(zip(site_names(4), residual_sites(4))) == {
        "Embedding": "blocks.0.hook_resid_pre", "Layer 0": "blocks.0.hook_resid_post", "Layer 1": "blocks.1.hook_resid_post",
        "Layer 2": "blocks.2.hook_resid_post", "Layer 3": "blocks.3.hook_resid_post"}


LAYOUTS = {
    # frame -> (prediction positions, source position and part of speech per prediction position), determiner skeleton.
    # F002 and F006 are the frames of Fig 4, F007 the frame of Fig 6. The source positions equal the map
    # {output position: head-initial position} stored in the research repository's results for these frames.
    "F002": ((6, 7, 8, 9, 10), (1, 2, 4, 5, 3), ("determiner", "noun", "determiner", "noun", "verb")),
    "F006": ((8, 9, 10, 11, 12, 13, 14), (1, 4, 3, 2, 6, 7, 5),
             ("determiner", "verb", "relativizer", "noun", "determiner", "noun", "verb")),
    "F007": ((10, 11, 12, 13, 14, 15, 16, 17, 18), (1, 5, 6, 4, 3, 2, 8, 9, 7),
             ("determiner", "determiner", "noun", "verb", "relativizer", "noun", "determiner", "noun", "verb")),
}


@pytest.mark.parametrize("frame_id", LAYOUTS)
def test_layout_of_the_paper_frames(frame_id):
    sentence = pairs_for_frame(frame_id, "det", 1)[0].original
    predictions, sources, parts = LAYOUTS[frame_id]
    assert prediction_positions(sentence) == predictions
    assert source_positions(sentence) == sources
    assert predicted_parts_of_speech(sentence) == parts


def test_fig_4_panels_point_at_the_words_named_in_the_captions():
    """Fig 4a: position 8 of F002 predicts the object's determiner, whose source is position 4; 4b: position 10 of
    F006 predicts the relativizer (source 3); 4c: position 10 of F002 the verb (source 3); 4d: position 9 the object noun (source 5)."""
    f002, f006 = dict(zip(LAYOUTS["F002"][0], zip(*LAYOUTS["F002"][1:]))), dict(zip(LAYOUTS["F006"][0], zip(*LAYOUTS["F006"][1:])))
    assert f002[8] == (4, "determiner") and f006[10] == (3, "relativizer") and f002[10] == (3, "verb") and f002[9] == (5, "noun")


@pytest.mark.parametrize("frame_id", ["F001", "F007", "F045", "F101"])
def test_source_position_holds_the_predicted_word(frame_id):
    clause = frame(frame_id).clause
    sentence = realise(clause, bare_example(clause))
    tokens = sequence(sentence.head_initial, sentence.head_final)
    n_words = len(sentence.head_initial)
    assert prediction_positions(sentence) == tuple(range(n_words + 1, 2 * n_words + 1))
    assert tokens[prediction_positions(sentence)[0]] == "<sep>" and prediction_positions(sentence)[-1] == len(tokens) - 2
    for position, source, part in zip(prediction_positions(sentence), source_positions(sentence), predicted_parts_of_speech(sentence)):
        assert tokens[position + 1] == tokens[source] and 1 <= source <= n_words
        assert part == PARTS_OF_SPEECH[sentence.head_initial_tokens[source - 1][0]]
