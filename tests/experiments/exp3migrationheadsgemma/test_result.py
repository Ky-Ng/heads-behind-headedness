"""The result container and LogitDif (``result``), and the checks the stored results satisfy."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.exp3migrationheadsgemma.config import N_PREFILL, PATCHING
from experiments.exp3migrationheadsgemma.patching import result_path
from experiments.exp3migrationheadsgemma.result import PatchingResult, logit_dif
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES

N_VALID = {"japanese": 318, "korean": 304}
"""Valid sentences of the 402 candidates per language, as stored by the run of 2026-11-30."""

PARTICLE_DIFFERS = {"japanese": 19, "korean": 22}
"""Pairs of 32 whose two sentences have different subject particles (e.g. が against は)."""


def test_logit_dif_endpoints(make_result):
    result = make_result()
    scaled = logit_dif(result.logits, result.base, result.counterfactual)
    assert scaled.shape == (3, 4, 14)
    assert np.allclose(scaled[:, -1, -1], 1.0) and np.allclose(scaled[:, :-1], 0.0) and np.allclose(scaled[:, -1, :-1], 0.0)


def test_logit_dif_is_the_two_token_normalised_difference():
    """d = logit(counterfactual's token) - logit(original's token); LogitDif = (d - d_original) / (d_counterfactual - d_original)."""
    base, counterfactual = np.array([[5.0, 1.0], [2.0, 0.0]]), np.array([[0.0, 6.0], [1.0, 3.0]])
    logits = np.array([[[2.0, 3.0], [9.0, 5.0]], [[0.0, 0.0], [0.0, 4.0]]])
    expected = [[(1 - -4) / (6 - -4), (-4 - -4) / (6 - -4)], [(0 - -2) / (2 - -2), (4 - -2) / (2 - -2)]]
    assert logit_dif(logits, base, counterfactual).tolist() == expected  # may leave [0, 1]: the last value is 1.5
    assert logit_dif(base, base, counterfactual).tolist() == [0.0, 0.0] and logit_dif(counterfactual, base, counterfactual).tolist() == [1.0, 1.0]


def test_result_round_trip(tmp_path, make_result):
    result = make_result()
    loaded = PatchingResult.load(result.save(tmp_path / "sub" / "patching.npz"))
    assert (loaded.language, loaded.target, loaded.n_candidates, loaded.n_valid, loaded.prefix_gap) == ("japanese", "matrix_verb", 10, 6, 0.0)
    assert type(loaded.language) is str and type(loaded.n_valid) is int and type(loaded.prefix_gap) is float
    assert np.array_equal(loaded.logits, result.logits) and list(loaded.original_tokens[0]) == list(result.original_tokens[0])


@pytest.mark.parametrize("key", LANGUAGES)
@pytest.mark.parametrize("target", N_PREFILL)
def test_stored_result(key, target):
    """Shapes and run-time checks of the six stored files (the paper's runs): 32 pairs, 35 sites, 10 + prefill columns."""
    result = PatchingResult.load(result_path(PATCHING, key, target))
    n_prefill = N_PREFILL[target]
    assert (result.language, result.target, result.n_candidates, result.n_valid, result.prefix_gap) == (key, target, 402, N_VALID[key], 0.0)
    assert result.logits.shape == (32, 35, 10 + n_prefill, 2) and result.logits.dtype == np.float32
    assert result.base.shape == result.counterfactual.shape == (32, 2)
    assert list(result.kinds) == ["english"] * 5 + ["template"] * 5 + ["target"] * n_prefill
    for tokens, english in ((result.original_tokens, result.original_english), (result.counterfactual_tokens, result.counterfactual_english)):
        for pair in range(32):
            assert ["▁" + word for word in str(english[pair]).split()] == list(tokens[pair, :5])
            assert list(tokens[pair, 5:10]) == ["<end_of_turn>", "\n", "<start_of_turn>", "model", "\n"]
    assert all(str(a) != str(b) for a, b in zip(result.original_scored, result.counterfactual_scored))
    # the original prefers its own token and the counterfactual its own, in every pair
    assert (result.base[:, 0] > result.base[:, 1]).all() and (result.counterfactual[:, 1] > result.counterfactual[:, 0]).all()
    mean = logit_dif(result.logits, result.base, result.counterfactual).mean(0)
    assert mean[-1, -1] == pytest.approx(1.0, abs=1e-6)  # last layer at the prediction position: the counterfactual
    assert np.abs(mean[-1, :-1]).max() < 1e-6          # last layer anywhere else: no effect
    assert np.abs(mean[:, 5:9]).max() < 0.06            # the template tokens before the last one carry next to nothing


@pytest.mark.parametrize("key", LANGUAGES)
def test_stored_prompt_of_pair_one(key):
    """The full prompt text of App. B.1 with the answer prefix for the matrix verb."""
    result = PatchingResult.load(result_path(PATCHING, key, "matrix_verb"))
    expected = {
        "japanese": "<bos><start_of_turn>user\nTranslate the following sentence from English to Japanese. Output only the translation: "
                    "the dog chases the cat<end_of_turn>\n<start_of_turn>model\n犬が猫を",
        "korean": "<bos><start_of_turn>user\nTranslate the following sentence from English to Korean. Output only the translation: "
                  "the dog follows the bird<end_of_turn>\n<start_of_turn>model\n개는 새를",
    }[key]
    assert str(result.original_prompt[0]) == expected
    assert (str(result.original_scored[0]), str(result.counterfactual_scored[0])) == {"japanese": ("追い", "眺"), "korean": ("▁따라", "▁잡")}[key]


@pytest.mark.parametrize("key", LANGUAGES)
def test_particles_are_the_models_own_and_can_differ_inside_a_pair(key):
    result = PatchingResult.load(result_path(PATCHING, key, "matrix_verb"))
    subject_particle, object_particle = 11, 13
    assert set(map(str, result.original_tokens[:, subject_particle])) <= set(LANGUAGES[key].subject_particles)
    assert set(map(str, result.original_tokens[:, object_particle])) <= set(LANGUAGES[key].object_particles)
    differs = sum(str(a) != str(b) for a, b in zip(result.original_tokens[:, subject_particle], result.counterfactual_tokens[:, subject_particle]))
    assert differs == PARTICLE_DIFFERS[key]
