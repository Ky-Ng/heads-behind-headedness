"""The prompt of App. B.1 and the greedy answer (``prompting``), on the stand-in tokenizer and on Gemma's own.

The tests with Gemma's tokenizer read it from the local Hugging Face cache and are skipped when it is not there.
"""

from __future__ import annotations

import json

import pytest
import transformers

from experiments.exp3migrationheadsgemma import prompting
from experiments.exp3migrationheadsgemma.config import END_OF_TURN, N_CANDIDATES, N_PREFILL, PATCHING, SEED, SPACE
from experiments.exp3migrationheadsgemma.constructions import FrameSentence, build_frame
from experiments.exp3migrationheadsgemma.patching import result_path
from experiments.exp3migrationheadsgemma.prompting import encode, greedy_answer, run_info, user_message
from experiments.exp3migrationheadsgemma.result import PatchingResult
from experiments.exp3migrationheadsgemma.stimuli import JAPANESE, KOREAN, LANGUAGES, Sentence, candidate_sentences, expected_pieces

TEMPLATE = [END_OF_TURN, "\n", "<start_of_turn>", "model", "\n"]


def test_user_message_is_one_line():
    message = user_message(KOREAN, "the dog follows the bird")
    assert message == "Translate the following sentence from English to Korean. Output only the translation: the dog follows the bird"
    assert "\n" not in message and "  " not in message


def test_encode_layout_on_the_stand_in(tokenizer):
    ids, english, template = encode(tokenizer, JAPANESE, Sentence("dog", "chases", "cat"))
    assert (len(ids), english, template) == (28, [18, 19, 20, 21, 22], [23, 24, 25, 26, 27])
    assert tokenizer.convert_ids_to_tokens(ids[:4]) == ["<bos>", "<start_of_turn>", "user", "\n"]
    assert tokenizer.convert_ids_to_tokens([ids[p] for p in template]) == TEMPLATE


def test_encode_takes_construction_sentences(tokenizer):
    sentence = FrameSentence(build_frame(("subject_gap",), ()), ("dog", "cat", "bird"), ("chases", "watches"))
    ids, english, template = encode(tokenizer, JAPANESE, sentence)
    assert tokenizer.convert_ids_to_tokens([ids[p] for p in english]) == [SPACE + word for word in sentence.words]
    assert len(english) == 9 and english[-1] + 1 == template[0] and template[-1] == len(ids) - 1


def test_encode_refuses_a_word_that_is_not_one_token(tokenizer):
    class Split(type(tokenizer)):
        def convert_ids_to_tokens(self, ids):
            return ["▁do", "g"] if not isinstance(ids, int) and len(ids) == 5 else super().convert_ids_to_tokens(ids)

    with pytest.raises(AssertionError, match="not one token each"):
        encode(Split(), JAPANESE, Sentence("dog", "chases", "cat"))


def test_greedy_answer_stops_before_end_of_turn_or_at_the_limit(model, tokenizer):
    ids = encode(tokenizer, JAPANESE, Sentence("dog", "chases", "cat"))[0]
    answer = greedy_answer(model, tokenizer, ids, 16)
    assert tokenizer.convert_ids_to_tokens(answer) == ["犬", "が", "猫", "を", "追い", "る", "。"]
    assert model.generate_calls == [{"max_new_tokens": 16}]
    assert tokenizer.convert_ids_to_tokens(greedy_answer(model, tokenizer, ids, 3)) == ["犬", "が", "猫"]
    korean = greedy_answer(model, tokenizer, encode(tokenizer, KOREAN, Sentence("dog", "follows", "bird"))[0], 16)
    assert tokenizer.convert_ids_to_tokens(korean) == ["개", "이", "▁새", "를", "▁따라", "다", "."]
    assert tokenizer.decode(korean) == "개이 새를 따라다."


def test_run_info_records_model_revision_versions_and_settings():
    info = run_info("cpu", seed=0, n_pairs=2)
    assert info["model_id"] == "google/gemma-3-4b-it" and info["model_revision"] == "093f9f388b31de276ce2de164bdc2081324b9767"
    assert info["dtype"] == "float32" and info["device"] == "cpu" and info["gpu"] is None
    assert list(info) == ["date_utc", "model_id", "model_revision", "dtype", "device", "gpu", "python", "torch", "transformers",
                          "tokenizers", "numpy", "seed", "n_pairs"]
    assert (info["seed"], info["n_pairs"]) == (0, 2) and info["transformers"] == transformers.__version__
    json.dumps(info)  # what a run writes next to its output


def test_load_model_pins_the_revision_and_precision(monkeypatch):
    calls = {}

    class Loaded:
        def eval(self):
            calls["eval"] = True
            return self

    def tokenizer_loader(name, **options):
        calls["tokenizer"] = (name, options)
        return "tokenizer"

    def model_loader(name, **options):
        calls["model"] = (name, options)
        return Loaded()

    monkeypatch.setattr(prompting.transformers.AutoTokenizer, "from_pretrained", tokenizer_loader)
    monkeypatch.setattr(prompting.transformers.AutoModelForCausalLM, "from_pretrained", model_loader)
    model, tokenizer = prompting.load_model("cuda")
    revision = "093f9f388b31de276ce2de164bdc2081324b9767"
    assert tokenizer == "tokenizer" and isinstance(model, Loaded) and calls["eval"]
    assert calls["tokenizer"] == ("google/gemma-3-4b-it", {"revision": revision})
    assert calls["model"] == ("google/gemma-3-4b-it", {"revision": revision, "dtype": prompting.torch.float32, "device_map": "cuda"})


# ---- Gemma's own tokenizer (local cache only) ------------------------------------------------------------------------


@pytest.mark.parametrize("key", LANGUAGES)
def test_gemma_english_words_are_single_tokens(gemma_tokenizer, key):
    language = LANGUAGES[key]
    for word in ("the", "that", *language.nouns, *language.verbs):
        assert len(gemma_tokenizer(" " + word, add_special_tokens=False)["input_ids"]) == 1, word


@pytest.mark.parametrize("key", LANGUAGES)
def test_gemma_target_pieces_are_vocabulary_tokens(gemma_tokenizer, key):
    language = LANGUAGES[key]
    vocabulary = gemma_tokenizer.get_vocab()
    for sentence in candidate_sentences(language, N_CANDIDATES, SEED):
        for accepted in expected_pieces(language, sentence):
            assert all(piece in vocabulary for piece in accepted), accepted


@pytest.mark.parametrize("key", LANGUAGES)
def test_gemma_prompt_layout(gemma_tokenizer, key):
    """The five English words are the last tokens of the user turn, and every sentence of a language has the same layout."""
    language = LANGUAGES[key]
    layouts = set()
    for sentence in candidate_sentences(language, 20, SEED):
        ids, english, template = encode(gemma_tokenizer, language, sentence)
        assert gemma_tokenizer.convert_ids_to_tokens([ids[p] for p in english]) == [SPACE + w for w in sentence.words]
        assert gemma_tokenizer.convert_ids_to_tokens([ids[p] for p in template]) == TEMPLATE
        assert template[-1] == len(ids) - 1 and english[-1] + 1 == template[0]
        assert "Output only the translation:" in gemma_tokenizer.decode(ids[:english[0]])
        layouts.add((len(ids), tuple(english)))
    assert layouts == {(28, (18, 19, 20, 21, 22))}


@pytest.mark.parametrize("key", LANGUAGES)
@pytest.mark.parametrize("target", N_PREFILL)
def test_gemma_prompts_reproduce_the_stored_ones(gemma_tokenizer, key, target):
    """``encode`` plus the stored prefilled tokens gives, for all 32 pairs, the prompt text and tokens stored by the run."""
    result = PatchingResult.load(result_path(PATCHING, key, target))
    n_prefill = N_PREFILL[target]
    for side in ("original", "counterfactual"):
        tokens, prompts, sentences = (getattr(result, f"{side}_{name}") for name in ("tokens", "prompt", "english"))
        for pair in range(len(result.logits)):
            _, subject, verb, _, obj = str(sentences[pair]).split()
            ids, english, template = encode(gemma_tokenizer, LANGUAGES[key], Sentence(subject, verb, obj))
            prefill = gemma_tokenizer.convert_tokens_to_ids([str(t) for t in tokens[pair, len(tokens[pair]) - n_prefill:]]) if n_prefill else []
            assert gemma_tokenizer.decode(ids + prefill) == str(prompts[pair])
            positions = english + template + list(range(len(ids), len(ids) + n_prefill))
            assert gemma_tokenizer.convert_ids_to_tokens([(ids + prefill)[p] for p in positions]) == [str(t) for t in tokens[pair]]
