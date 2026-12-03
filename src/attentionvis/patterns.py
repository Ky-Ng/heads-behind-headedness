"""Attention patterns of the trained model on one sentence (Sec 5, Fig 7).

The model reads ``<bos> HEAD-INITIAL <sep> HEAD-FINAL`` (Sec 3.2). :func:`collect` runs one such sequence through
the Hugging Face ``GPT2LMHeadModel`` and keeps the attention probabilities of every head of every layer, and
whether the model translates the sentence. :func:`head_initial_attention` cuts out what Fig 7 shows for one head:
the head-initial words as queries, ``<bos>`` and the head-initial words as keys. Attention is causal, so a
head-initial word sees nothing else.

The model is loaded with eager attention (:func:`load_eager`): the default scaled-dot-product kernel does not
return attention probabilities. The sequence is run at position offset 0, like the patching experiments of Sec 4.
The probabilities equal TransformerLens's ``blocks.L.attn.hook_pattern`` on the bridge of
``residualpatching.model.load_bridge`` (``tests/attentionvis/test_patterns.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Float

from grammar.vocab import SEP, VOCAB
from residualpatching.headoutput import teacher_forced_correct
from residualpatching.model import load_hf

if TYPE_CHECKING:
    from transformers import GPT2LMHeadModel


@dataclass(frozen=True)
class SentencePatterns:
    """The attention of every head on one sentence.

    Parameters
    ----------
    tokens : tuple[str, ...]
        The sequence ``<bos> HEAD-INITIAL <sep> HEAD-FINAL``.
    patterns : Float[np.ndarray, "layer head query key"]
        Attention probabilities in half precision (float16), the precision the research code stored them in and
        drew Fig 7 from. Row ``query`` sums to 1 over the keys ``0 .. query``; later keys are 0.
    correct : bool
        Whether the model translates the sentence: at every position from ``<sep>`` to the second-to-last, the
        top logit is the next head-final word (``residualpatching.headoutput.teacher_forced_correct``). With
        the gold prefix given this equals greedy decoding reproducing the whole head-final sentence.

    Examples
    --------
    >>> patterns = SentencePatterns(("<bos>", "dogs", "nap", "<sep>", "dogs", "nap"), np.zeros((4, 2, 6, 6), np.float16), True)
    >>> patterns.sep
    3
    """

    tokens: tuple[str, ...]
    patterns: Float[np.ndarray, "layer head query key"]
    correct: bool

    @property
    def sep(self) -> int:
        """Position of ``<sep>``: the number of positions before it, ``<bos>`` and the head-initial words.

        Returns
        -------
        int

        Examples
        --------
        >>> SentencePatterns(("<bos>", "dogs", "nap", "<sep>", "dogs", "nap"), np.zeros((4, 2, 6, 6), np.float16), True).sep
        3
        """
        return self.tokens.index(SEP)


def load_eager(checkpoint: Path | None = None) -> GPT2LMHeadModel:
    """The checkpoint as a Hugging Face model with eager attention, on the CPU, in evaluation mode.

    Parameters
    ----------
    checkpoint : Path, optional
        A folder with ``config.json`` and ``model.safetensors``. Default: the paper's checkpoint, found by
        ``residualpatching.model.checkpoint_dir``. The model is loaded by ``residualpatching.model.load_hf``.

    Returns
    -------
    GPT2LMHeadModel
        Called with ``output_attentions=True`` it returns the attention probabilities of every layer.

    Examples
    --------
    >>> model = load_eager()  # doctest: +SKIP
    >>> model.config.n_layer, model.config.n_head  # doctest: +SKIP
    (4, 2)
    """
    return load_hf(checkpoint, attn_implementation="eager")


@torch.no_grad()
def collect(model: GPT2LMHeadModel, tokens: Sequence[str]) -> SentencePatterns:
    """Run one sentence and keep every head's attention probabilities.

    Parameters
    ----------
    model : GPT2LMHeadModel
        From :func:`load_eager`.
    tokens : Sequence[str]
        ``<bos> HEAD-INITIAL <sep> HEAD-FINAL`` (``grammar.vocab.sequence``), the head-final side being the
        correct translation.

    Returns
    -------
    SentencePatterns

    Raises
    ------
    ValueError
        When the sequence does not have as many positions after ``<sep>`` as between ``<bos>`` and ``<sep>``
        (an odd length).

    Examples
    --------
    A random one-layer model in place of the checkpoint.

    >>> from transformers import GPT2Config, GPT2LMHeadModel
    >>> config = GPT2Config(vocab_size=len(VOCAB), n_positions=16, n_embd=8, n_layer=1, n_head=2, bos_token_id=None,
    ...                     eos_token_id=None, attn_implementation="eager")
    >>> patterns = collect(GPT2LMHeadModel(config).eval(), ("<bos>", "dogs", "nap", "<sep>", "dogs", "nap"))
    >>> patterns.patterns.shape, patterns.patterns.dtype
    ((1, 2, 6, 6), dtype('float16'))
    >>> bool(np.allclose(patterns.patterns.astype(float).sum(-1), 1, atol=2e-3))
    True
    >>> float(np.triu(patterns.patterns, 1).max())  # no attention to later positions
    0.0

    On the paper's checkpoint, with the sentence of Fig 7a.

    >>> tokens = "<bos> the dog chases this cat <sep> the dog this cat chases".split()
    >>> patterns = collect(load_eager(), tokens)  # doctest: +SKIP
    >>> patterns.patterns.shape, patterns.correct  # doctest: +SKIP
    ((4, 2, 12, 12), True)
    """
    device = next(model.parameters()).device
    ids = torch.tensor([VOCAB.encode(tokens)], device=device)
    out = model(input_ids=ids, output_attentions=True)
    patterns = torch.stack(out.attentions, 1)[0]  # [layer, head, query, key]
    correct = bool(teacher_forced_correct(out.logits, ids)[0])
    return SentencePatterns(tuple(tokens), patterns.half().cpu().numpy(), correct)


def head_initial_attention(patterns: SentencePatterns, layer: int, head: int) -> Float[np.ndarray, "query key"]:
    """One head's attention among ``<bos>`` and the head-initial words: the matrix of Fig 7.

    Parameters
    ----------
    patterns : SentencePatterns
    layer, head : int
        Zero-based. The Anchor Token Head of Sec 5 is layer 1, head 0.

    Returns
    -------
    Float[np.ndarray, "query key"]
        Square, ``sep`` rows and columns, float64. Row and column 0 are ``<bos>``, which is a key but not a
        query of the figure; its row is kept so that row ``i`` and column ``i`` are the same token.

    Examples
    --------
    >>> values = np.zeros((2, 2, 6, 6), np.float16)
    >>> values[1, 0, 2, :3] = [0.75, 0.0, 0.25]
    >>> patterns = SentencePatterns(("<bos>", "dogs", "nap", "<sep>", "dogs", "nap"), values, True)
    >>> head_initial_attention(patterns, 1, 0)
    array([[0.  , 0.  , 0.  ],
           [0.  , 0.  , 0.  ],
           [0.75, 0.  , 0.25]])
    """
    return patterns.patterns[layer, head, :patterns.sep, :patterns.sep].astype(np.float64)
