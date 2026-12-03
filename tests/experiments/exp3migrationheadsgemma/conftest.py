"""Stand-ins for Gemma and its tokenizer, so that every model-dependent code path runs on a CPU without weights.

``FakeTokenizer`` lays a prompt out like Gemma's tokenizer does (same chat markup, one token per English word with
the word-boundary mark, 28 tokens for a ``the N V the N`` prompt). ``FakeTranslator`` is a small ``torch`` module
with the parts the experiment touches: a submodule owning ``embed_tokens`` and ``layers`` (the patch sites of
``residualpatching.hf_patch``), a forward pass returning ``.logits``, and a greedy ``generate``.

The fake translates by rule, and it does so through its residual stream, so patching it is meaningful: the stream
has one block of dimensions holding the token at each position and one holding the next-token prediction. Layer 0
copies, layer 1 (the "Migration" layer) reads the English words from the earlier positions of the stream and writes
the next head-final token into the prediction block of the current position, layer 2 copies. Patching the source
English word before layer 1 therefore gives LogitDif 1, and so does patching the prediction position after it: the
signature of Figs 9-11 in miniature.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from experiments.exp3migrationheadsgemma.config import END_OF_TURN, N_PREFILL, SPACE, USER_PROMPT
from experiments.exp3migrationheadsgemma.result import PatchingResult
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES

SPECIALS = ("<pad>", "<bos>", "<start_of_turn>", END_OF_TURN, "\n")
ENDINGS = {"Japanese": ("る", "。"), "Korean": ("다", ".")}
COMMA = "、"
BROKEN_VERBS = frozenset({"hugs", "mocks"})
"""Verbs after whose subject the fake writes a comma, so that some candidate sentences are not valid."""


class FakeTokenizer:
    """A word-level tokenizer with Gemma's prompt layout."""

    def __init__(self) -> None:
        words = re.findall(r"[A-Za-z]+|[.:]", USER_PROMPT.format(language="Japanese Korean", english=""))
        pieces = [*SPECIALS, "user", "model", ".", ":", COMMA]
        pieces += [w for w in words if w.isalpha()] + [SPACE + w for w in words if w.isalpha()]
        pieces += [SPACE + "the", SPACE + "that"]
        for language in LANGUAGES.values():
            pieces += [SPACE + word for word in (*language.nouns, *language.verbs)]
            for piece in (*language.nouns.values(), *language.verbs.values(), *language.subject_particles,
                          *language.object_particles, *ENDINGS[language.name]):
                pieces += [piece, SPACE + piece]
        self.pieces = list(dict.fromkeys(pieces))
        self.ids = {piece: index for index, piece in enumerate(self.pieces)}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True and len(messages) == 1 and messages[0]["role"] == "user"
        return f"<bos><start_of_turn>user\n{messages[0]['content']}{END_OF_TURN}\n<start_of_turn>model\n"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        pieces = []
        for chunk in re.split(r"(<bos>|<start_of_turn>|<end_of_turn>|\n)", text):
            if chunk in SPECIALS:
                pieces.append(chunk)
                continue
            for index, word in enumerate(chunk.split(" ")):
                for part in re.findall(r"[^.:]+|[.:]", word):  # "Japanese." -> "Japanese", "."
                    pieces.append((SPACE if index and part not in ".:" else "") + part)
        return {"input_ids": [self.ids[piece] for piece in pieces]}

    def convert_tokens_to_ids(self, tokens):
        return self.ids[tokens] if isinstance(tokens, str) else [self.ids[token] for token in tokens]

    def convert_ids_to_tokens(self, ids):
        return self.pieces[ids] if isinstance(ids, int) else [self.pieces[index] for index in ids]

    def decode(self, ids):
        return "".join(self.pieces[index] for index in ids).replace(SPACE, " ")


class CopyLayer(nn.Module):
    """A decoder layer that leaves the stream as it is (a new tensor, in a tuple like a Hugging Face layer)."""

    def forward(self, stream):
        return (stream.clone(),)


class MigrationLayer(nn.Module):
    """Reads the tokens of the positions so far from the stream and writes the next answer token's prediction."""

    def __init__(self, tokenizer: FakeTokenizer) -> None:
        super().__init__()
        self.tokenizer = tokenizer

    def answer(self, pieces: list[str]) -> list[str]:
        """The whole head-final answer to a prompt: nouns with particles in English order, then the verbs reversed."""
        end = pieces.index(END_OF_TURN)
        language = next(language for language in LANGUAGES.values() if SPACE + language.name in pieces[:end])
        words = [piece[1:] for piece in pieces[pieces.index(":") + 1:end]]
        nouns, verbs = [w for w in words if w in language.nouns], [w for w in words if w in language.verbs]
        mark = SPACE if language.spaced else ""
        out = []
        for index, noun in enumerate(nouns):
            particles = language.object_particles if index else language.subject_particles
            out += [(mark if out else "") + language.nouns[noun], particles[len(noun) % len(particles)]]
            if index == 0 and verbs[0] in BROKEN_VERBS:
                out.append(COMMA)
        ending, stop = ENDINGS[language.name]
        for verb in reversed(verbs):
            out += [mark + language.verbs[verb], ending]
        return [*out, stop, END_OF_TURN]

    def forward(self, stream):
        vocab = len(self.tokenizer.pieces)
        out = stream.clone()
        out[..., vocab:] = 0.0
        for row, ids in enumerate(stream[..., :vocab].argmax(-1).tolist()):
            pieces = self.tokenizer.convert_ids_to_tokens(ids)
            for position in range(len(pieces)):
                seen = pieces[:position + 1]
                if END_OF_TURN not in seen:
                    continue
                step = position - (seen.index(END_OF_TURN) + 4)  # answer tokens written so far
                answer = self.answer(seen)
                if 0 <= step < len(answer):
                    out[row, position, vocab + self.tokenizer.ids[answer[step]]] = 1.0
        return (out,)


class FakeTranslator(nn.Module):
    """A three-layer rule-based translator with the interface of a Hugging Face causal language model."""

    def __init__(self, tokenizer: FakeTokenizer) -> None:
        super().__init__()
        vocab = len(tokenizer.pieces)
        self.tokenizer, self.vocab = tokenizer, vocab
        self.decoder = nn.Module()
        self.decoder.embed_tokens = nn.Embedding(vocab, 2 * vocab)
        with torch.no_grad():
            self.decoder.embed_tokens.weight.zero_()
            self.decoder.embed_tokens.weight[:, :vocab] = torch.eye(vocab)
        self.decoder.layers = nn.ModuleList([CopyLayer(), MigrationLayer(tokenizer), CopyLayer()])
        self.generate_calls: list[dict] = []

    @property
    def device(self) -> torch.device:
        return self.decoder.embed_tokens.weight.device

    def forward(self, input_ids):
        stream = self.decoder.embed_tokens(input_ids)
        for layer in self.decoder.layers:
            stream = layer(stream)[0]
        return SimpleNamespace(logits=10.0 * stream[..., self.vocab:])

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, do_sample):
        assert do_sample is False and input_ids.shape[0] == 1
        self.generate_calls.append({"max_new_tokens": max_new_tokens})
        ids = input_ids
        for _ in range(max_new_tokens):
            following = self(ids).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, following], dim=1)
            if int(following) == self.tokenizer.ids[END_OF_TURN]:
                break
        return ids


@pytest.fixture(scope="session")
def tokenizer() -> FakeTokenizer:
    """The stand-in tokenizer."""
    return FakeTokenizer()


@pytest.fixture()
def model(tokenizer) -> FakeTranslator:
    """The stand-in model, on the CPU, in evaluation mode."""
    return FakeTranslator(tokenizer).eval()


@pytest.fixture(scope="session")
def gemma_tokenizer():
    """Gemma's own tokenizer from the local Hugging Face cache; tests using it are skipped when it is not there."""
    transformers = pytest.importorskip("transformers")
    from experiments.exp3migrationheadsgemma.config import MODEL_ID, MODEL_REVISION
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    except Exception as error:  # not cached on this machine (the tests never use the network)
        pytest.skip(f"{MODEL_ID} tokenizer not in the local cache: {error}")


def synthetic_result(target: str = "matrix_verb", n_pairs: int = 3, n_sites: int = 4) -> PatchingResult:
    """A small Japanese result whose LogitDif is 1 at the last site and last column and 0 elsewhere."""
    kinds = np.array(["english"] * 5 + ["template"] * 5 + ["target"] * N_PREFILL[target])
    base, cf = np.tile([6.0, 1.0], (n_pairs, 1)), np.tile([0.0, 7.0], (n_pairs, 1))
    logits = np.tile(base[:, None, None, :], (1, n_sites, len(kinds), 1))
    logits[:, -1, -1] = cf
    tokens = np.array([["▁the", "▁dog", "▁chases", "▁the", "▁cat", "<end_of_turn>", "\n", "<start_of_turn>", "model", "\n",
                        "犬", "は", "猫", "を"][:len(kinds)]] * n_pairs)
    text = np.array(["x"] * n_pairs)
    return PatchingResult(language="japanese", target=target, logits=logits, base=base, counterfactual=cf, kinds=kinds,
                          original_tokens=tokens, counterfactual_tokens=tokens, original_scored=np.array(["追い"] * n_pairs),
                          counterfactual_scored=np.array(["抱"] * n_pairs), original_english=text, counterfactual_english=text,
                          original_answer=text, counterfactual_answer=text, original_prompt=text, counterfactual_prompt=text,
                          n_candidates=10, n_valid=6, prefix_gap=0.0)


@pytest.fixture()
def make_result():
    """The factory :func:`synthetic_result`, for tests that need a result without a model."""
    return synthetic_result
