"""Tests of grammar/vocab.py: token ids equal the trained checkpoint's; the sequence template."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from grammar.datasets import N_POSITIONS
from grammar.unused_words import UNUSED_WORDS
from grammar.vocab import (
    BOS, BOS_ID, PAD, PAD_ID, SEP, SEP_ID, SPECIAL_TOKENS, VOCAB, Vocabulary, lexicon_words, sequence, sequence_length,
)

# sha256 of "\n".join(tokens), tokens in id order 0..270, read from `model.vocab` of the tokenizer.json of the
# trained checkpoint gpt2-4l2h256d-s42/step075000 (the same list as ("<pad>", "<bos>", "<sep>") followed by the
# sorted vocabulary of the research code's lexicon object).
TOKENS_SHA256 = "a362ac33d96d46dd76e9f25a5f6b85c62cc0de77670df08a6bafa9e360fb2fea"


def test_special_tokens() -> None:
    assert (PAD, BOS, SEP) == ("<pad>", "<bos>", "<sep>") and SPECIAL_TOKENS == ("<pad>", "<bos>", "<sep>")
    assert (PAD_ID, BOS_ID, SEP_ID) == (0, 1, 2)
    assert VOCAB.tokens[:3] == SPECIAL_TOKENS
    assert "<eos>" not in VOCAB.tokens and "<unk>" not in VOCAB.tokens


def test_vocabulary_size() -> None:
    assert len(lexicon_words()) == 215 and len(UNUSED_WORDS) == 53
    assert len(VOCAB) == 271 == 3 + 215 + 53
    assert list(VOCAB.tokens[3:]) == sorted(VOCAB.tokens[3:])
    assert set(VOCAB.tokens[3:]) == lexicon_words() | set(UNUSED_WORDS)


def test_token_ids_equal_the_checkpoint_digest() -> None:
    assert hashlib.sha256("\n".join(VOCAB.tokens).encode()).hexdigest() == TOKENS_SHA256
    assert [VOCAB.id(t) for t in ("aardvark", "aardvarks", "admire", "cats", "that", "which", "who", "zooms")] == [
        3, 4, 5, 26, 195, 237, 240, 270]     # read from the tokenizer.json of the checkpoint


@pytest.mark.checkpoint
def test_token_ids_equal_the_checkpoint_files(checkpoint_dir: Path) -> None:
    tokenizer = json.loads((checkpoint_dir / "tokenizer.json").read_text())
    ids = tokenizer["model"]["vocab"]
    assert ids == {token: i for i, token in enumerate(VOCAB.tokens)}
    assert [(t["id"], t["content"]) for t in tokenizer["added_tokens"]][:3] == [(0, "<pad>"), (1, "<bos>"), (2, "<sep>")]
    config = json.loads((checkpoint_dir / "config.json").read_text())
    assert config["vocab_size"] == len(VOCAB) == 271
    assert config["n_positions"] == N_POSITIONS == 189
    assert (config["pad_token_id"], config["bos_token_id"], config["eos_token_id"]) == (PAD_ID, BOS_ID, None)


def test_encode_decode_round_trip() -> None:
    assert VOCAB.decode(VOCAB.encode(VOCAB.tokens)) == list(VOCAB.tokens)
    assert VOCAB.encode(["<bos>", "the", "<sep>"]) == [1, VOCAB.id("the"), 2]
    with pytest.raises(KeyError):
        VOCAB.encode(["<eos>"])
    with pytest.raises(ValueError):
        Vocabulary(("a", "a"))


def test_sequence_template() -> None:
    """Sec 2.2: <bos> head-initial <sep> head-final (the code has no <eos>, see README)."""
    assert sequence(["a", "b", "c"], ["a", "c", "b"]) == ["<bos>", "a", "b", "c", "<sep>", "a", "c", "b"]
    assert [sequence_length(n) for n in (2, 8, 44)] == [6, 18, 90]

