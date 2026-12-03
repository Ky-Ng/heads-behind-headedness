"""Pair selection, prefill and patching (``patching``, ``run_patching.py``) end to end on the stand-in model.

The stand-in moves each word from its English position to the prediction position in its middle layer, so the
expected LogitDif grid is known exactly: 1 at the source English word before that layer, 1 at the prediction
position from that layer on, 0 everywhere else.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from experiments.exp3migrationheadsgemma import run_patching
from experiments.exp3migrationheadsgemma.config import N_PREFILL, SOURCE_WORD
from experiments.exp3migrationheadsgemma.patching import patch_language, patch_target, prefix_gap, result_path, run_info_path, select_pairs
from experiments.exp3migrationheadsgemma.result import PatchingResult, logit_dif
from experiments.exp3migrationheadsgemma.stimuli import JAPANESE, LANGUAGES, Sentence, candidate_sentences, follows_template, verb_piece

N_PAIRS, N_SMOKE_CANDIDATES = 3, 24


@pytest.fixture()
def selection(model, tokenizer):
    """Three Japanese pairs selected on the stand-in model."""
    return select_pairs(model, tokenizer, JAPANESE, N_PAIRS, N_SMOKE_CANDIDATES)


def test_select_pairs_keeps_valid_sentences_and_pairs_them(model, tokenizer, selection):
    pairs, answers, n_checked = selection
    candidates = candidate_sentences(JAPANESE, N_SMOKE_CANDIDATES, 0)
    assert n_checked == len(candidates) == N_SMOKE_CANDIDATES + 2 and len(pairs) == N_PAIRS
    assert all(call == {"max_new_tokens": 16} for call in model.generate_calls) and len(model.generate_calls) == n_checked
    valid = [s for s in candidates if s.verb not in ("hugs", "mocks")]  # the stand-in breaks the template for these verbs
    assert list(answers) == valid and 0 < len(valid) < len(candidates)
    assert all(follows_template(JAPANESE, s, tokenizer.convert_ids_to_tokens(answer)) for s, answer in answers.items())
    assert pairs[0][0] == Sentence("dog", "chases", "cat")  # the language's first example is valid and opens pair 1
    used = [s for pair in pairs for s in pair]
    assert len(set(used)) == 2 * N_PAIRS
    for original, other in pairs:
        assert not {original.subject, original.object} & {other.subject, other.object}
        assert verb_piece(JAPANESE, original.verb) != verb_piece(JAPANESE, other.verb)


def test_select_pairs_fails_when_the_valid_sentences_run_out(model, tokenizer):
    with pytest.raises(AssertionError, match="Japanese: only"):
        select_pairs(model, tokenizer, JAPANESE, 20, 6)


def test_prefix_gap_is_relative_to_the_stream_size():
    a = torch.ones(2, 4, 3) * 4
    b = a.clone()
    b[1, 1, 0] = 5.0
    assert prefix_gap(a, b, 1) == 0.0 and prefix_gap(a, b, 2) == 0.25


@pytest.mark.parametrize("target", N_PREFILL)
def test_patch_target_gives_the_migration_signature(model, tokenizer, selection, target):
    pairs, answers, n_checked = selection
    result = patch_target(model, tokenizer, "japanese", target, pairs, answers, n_checked)
    n_prefill = N_PREFILL[target]
    assert result.logits.shape == (N_PAIRS, 4, 10 + n_prefill, 2) and result.logits.dtype == np.float32
    assert list(result.kinds) == ["english"] * 5 + ["template"] * 5 + ["target"] * n_prefill
    assert (result.language, result.target, result.n_candidates, result.n_valid, result.prefix_gap) == ("japanese", target, n_checked, len(answers), 0.0)
    expected = np.zeros((N_PAIRS, 4, 10 + n_prefill))
    expected[:, :2, SOURCE_WORD[target]] = 1.0  # embedding and layer 0: the word is still at its English position
    expected[:, 2:, -1] = 1.0                   # layers 1 and 2: it is at the prediction position
    assert np.array_equal(logit_dif(result.logits, result.base, result.counterfactual), expected)
    for pair, (original, other) in enumerate(pairs):
        assert (str(result.original_english[pair]), str(result.counterfactual_english[pair])) == (original.english, other.english)
        assert list(result.original_tokens[pair][:5]) == ["▁" + word for word in original.words]
        assert list(result.original_tokens[pair][5:10]) == ["<end_of_turn>", "\n", "<start_of_turn>", "model", "\n"]
        answer = tokenizer.convert_ids_to_tokens(answers[original])
        assert list(result.original_tokens[pair][10:]) == answer[:n_prefill] and str(result.original_scored[pair]) == answer[n_prefill]
        assert str(result.original_prompt[pair]).endswith("<start_of_turn>model\n" + "".join(answer[:n_prefill]))
        assert str(result.original_answer[pair]) == "".join(answer)
        assert str(result.original_scored[pair]) != str(result.counterfactual_scored[pair])


def test_patch_target_checks_the_teacher_forced_prediction(model, tokenizer, selection):
    pairs, answers, n_checked = selection
    wrong = dict(answers)
    wrong[pairs[0][0]] = answers[pairs[0][0]][::-1]  # not what the model writes after this prompt
    with pytest.raises(AssertionError, match="teacher-forced prediction differs"):
        patch_target(model, tokenizer, "japanese", "matrix_verb", pairs, wrong, n_checked)


def test_patch_language_writes_results_and_run_info(model, tokenizer, tmp_path, capsys):
    paths = patch_language(model, tokenizer, "korean", ["subject_noun", "matrix_verb"], tmp_path, 2, 16, "cpu")
    assert paths == [result_path(tmp_path, "korean", "subject_noun"), result_path(tmp_path, "korean", "matrix_verb")]
    first, second = (PatchingResult.load(path) for path in paths)
    assert first.logits.shape == (2, 4, 10, 2) and second.logits.shape == (2, 4, 14, 2)
    assert list(first.original_english) == list(second.original_english)  # the same pairs for every target
    assert str(second.original_tokens[0, 12]).startswith("▁")  # Korean object noun follows a space
    for path, target in zip(paths, ("subject_noun", "matrix_verb")):  # one record per result file
        assert run_info_path(path) == tmp_path / "korean" / f"patching_{target}_run_info.json"
        info = json.loads(run_info_path(path).read_text())
        assert (info["language"], info["target"], info["seed"], info["n_pairs"], info["n_candidates"]) == ("korean", target, 0, 2, 18)
        assert info["n_valid"] == first.n_valid and info["torch"] == torch.__version__ and info["device"] == "cpu"
        assert info["model_revision"] == "093f9f388b31de276ce2de164bdc2081324b9767"
    printed = capsys.readouterr().out
    assert "== korean:" in printed and "the dog follows the bird" in printed and "prefix gap 0.0e+00" in printed


def test_run_patching_smoke_end_to_end(model, tokenizer, tmp_path, monkeypatch, capsys):
    """``run_patching.py --smoke N --device cpu``: writes under the smoke folder, skips what exists, recomputes with ``--force``."""
    loads = []
    monkeypatch.setattr(run_patching, "SMOKE", tmp_path / "smoke")
    monkeypatch.setattr(run_patching, "PATCHING", tmp_path / "results")
    monkeypatch.setattr(run_patching, "load_model", lambda device: loads.append(device) or (model, tokenizer))
    run_patching.main(["--smoke", "2", "--device", "cpu"])
    folder = tmp_path / "smoke" / "patching"
    files = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
    assert files == sorted(f"{key}/patching_{target}{suffix}" for key in LANGUAGES for target in N_PREFILL for suffix in (".npz", "_run_info.json"))
    assert loads == ["cpu"] and not (tmp_path / "results").exists()
    result = PatchingResult.load(result_path(folder, "japanese", "matrix_verb"))
    assert result.logits.shape == (2, 4, 14, 2) and result.n_candidates == 18  # 2 examples + 8 N candidates

    stamp = result_path(folder, "japanese", "matrix_verb").stat().st_mtime_ns
    capsys.readouterr()
    run_patching.main(["--smoke", "2", "--device", "cpu"])  # everything exists: the model is not even loaded
    assert loads == ["cpu"] and "japanese: all results exist" in capsys.readouterr().out
    assert result_path(folder, "japanese", "matrix_verb").stat().st_mtime_ns == stamp

    result_path(folder, "korean", "object_noun").unlink()  # one missing result: only that one is recomputed
    records = {target: run_info_path(result_path(folder, "korean", target)).read_bytes() for target in N_PREFILL}
    run_patching.main(["--smoke", "2", "--device", "cpu", "--language", "korean"])
    assert loads == ["cpu", "cpu"] and result_path(folder, "korean", "object_noun").exists()
    for target in ("subject_noun", "matrix_verb"):  # the records of the results that were kept are kept too
        assert run_info_path(result_path(folder, "korean", target)).read_bytes() == records[target]
    assert json.loads(run_info_path(result_path(folder, "korean", "object_noun")).read_text())["target"] == "object_noun"

    # Some file systems keep modification times to the second: date the file back so that a rewrite is visible.
    old = stamp - 10**10
    os.utime(result_path(folder, "japanese", "matrix_verb"), ns=(old, old))
    run_patching.main(["--smoke", "2", "--device", "cpu", "--language", "japanese", "--force"])
    assert loads == ["cpu"] * 3 and result_path(folder, "japanese", "matrix_verb").stat().st_mtime_ns > old


def test_run_patching_without_smoke_uses_the_paper_settings(model, tokenizer, tmp_path, monkeypatch):
    """Without ``--smoke`` the script asks for 32 pairs from 400 candidates and writes under ``results/patching``."""
    calls = []
    monkeypatch.setattr(run_patching, "PATCHING", tmp_path / "results")
    monkeypatch.setattr(run_patching, "load_model", lambda device: (model, tokenizer))
    monkeypatch.setattr(run_patching, "patch_language", lambda *args: calls.append(args[2:]))
    run_patching.main(["--language", "japanese"])
    assert calls == [("japanese", ["subject_noun", "object_noun", "matrix_verb"], tmp_path / "results", 32, 400, "cuda")]


def test_the_stored_results_are_complete_so_the_default_run_has_nothing_to_do(monkeypatch, capsys):
    monkeypatch.setattr(run_patching, "load_model", lambda device: pytest.fail("the model must not be loaded"))
    run_patching.main([])
    printed = capsys.readouterr().out
    assert "japanese: all results exist" in printed and "korean: all results exist" in printed
