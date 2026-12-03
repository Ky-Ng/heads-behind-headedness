"""Where the toy model is patched and scored: residual-stream sites (layers) and token positions (Sec 3.3, Sec 4.1).

Sec 4.1: "for each token t and layer l, we patch the residual stream between each transformer layer from the
counterfactual prompt to the original prompt for all token positions and layers (t, l)", with the footnote
"The residual stream after an attention and MLP computation".

Layers. A site is a TransformerLens hook name. :func:`residual_sites` lists the rows of Fig 4 from bottom to
top: the stream entering layer 0 (token plus position embedding), then the stream leaving each layer.
Layers are counted from 0, as in the paper. The row labels ``Embedding``, ``Layer 0``, ... of these sites are
``residualpatching.hf_patch.site_names``, shared with the figures of the large model.

Positions. A sequence is ``<bos> head-initial <sep> head-final`` (``grammar.vocab.sequence``). With ``n`` words
per side, ``<bos>`` is position 0, the head-initial words are positions ``1 .. n``, ``<sep>`` is ``n + 1`` and
the head-final words are ``n + 2 .. 2n + 1``. The model at position ``p`` predicts the token at ``p + 1``.
A **prediction position** is a position whose next token is a head-final word; the **source position** of a
prediction position is the head-initial position of the word it predicts (the paper's "head-initial source
position" and "head-final prediction position", Fig 3).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from grammar.linearise import SentencePair

EMBEDDING_SITE: str = "blocks.0.hook_resid_pre"
"""The residual stream entering layer 0: the row "Embedding" of Fig 4."""

PARTS_OF_SPEECH: Mapping[str, str] = MappingProxyType({
    "DET": "determiner", "ADJ": "adjective", "N": "noun", "REL": "relativizer", "V": "verb", "ADV": "adverb",
})
"""Token kind of ``grammar.linearise`` -> part of speech as named in Table 2."""


def residual_sites(n_layers: int) -> tuple[str, ...]:
    """The patched residual-stream sites of a model, in the row order of Fig 4 (bottom to top).

    Parameters
    ----------
    n_layers : int

    Returns
    -------
    tuple[str, ...]
        ``n_layers + 1`` TransformerLens hook names, aligned with the row labels
        ``residualpatching.hf_patch.site_names(n_layers)``. ``blocks.L.hook_resid_post`` is the same tensor as
        ``blocks.L+1.hook_resid_pre``, so only the first ``hook_resid_pre`` is listed.

    Examples
    --------
    >>> residual_sites(2)
    ('blocks.0.hook_resid_pre', 'blocks.0.hook_resid_post', 'blocks.1.hook_resid_post')
    """
    return (EMBEDDING_SITE, *(f"blocks.{layer}.hook_resid_post" for layer in range(n_layers)))


def prediction_positions(sentence: SentencePair) -> tuple[int, ...]:
    """The positions whose next token is a head-final word: ``<sep>`` and every head-final word but the last.

    Parameters
    ----------
    sentence : SentencePair

    Returns
    -------
    tuple[int, ...]
        ``n + 1 .. 2n`` for a sentence of ``n`` words per side.

    Examples
    --------
    >>> from grammar.lexicalise import bare_example
    >>> from grammar.linearise import realise
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N V N")
    >>> sentence = realise(tree, bare_example(tree))
    >>> sentence.head_initial, sentence.head_final
    (('the', 'aardvark', 'admires', 'the', 'bird'), ('the', 'aardvark', 'the', 'bird', 'admires'))
    >>> prediction_positions(sentence)
    (6, 7, 8, 9, 10)
    """
    n_words = len(sentence.head_initial)
    return tuple(range(n_words + 1, 2 * n_words + 1))


def source_positions(sentence: SentencePair) -> tuple[int, ...]:
    """For each prediction position, the head-initial position of the word it predicts.

    Parameters
    ----------
    sentence : SentencePair

    Returns
    -------
    tuple[int, ...]
        Aligned with :func:`prediction_positions`.

    Examples
    --------
    Position 10 of ``<bos> the aardvark admires the bird <sep> the aardvark the bird admires`` predicts ``admires``,
    which stands at position 3.

    >>> from grammar.lexicalise import bare_example
    >>> from grammar.linearise import realise
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N V N")
    >>> source_positions(realise(tree, bare_example(tree)))
    (1, 2, 4, 5, 3)
    """
    return tuple(1 + index for index in sentence.source)


def predicted_parts_of_speech(sentence: SentencePair) -> tuple[str, ...]:
    """For each prediction position, the part of speech of the word it predicts.

    Parameters
    ----------
    sentence : SentencePair

    Returns
    -------
    tuple[str, ...]
        Values of :data:`PARTS_OF_SPEECH`, aligned with :func:`prediction_positions`.

    Examples
    --------
    >>> from grammar.lexicalise import bare_example
    >>> from grammar.linearise import realise
    >>> from grammar.structure import parse_skeleton
    >>> tree = parse_skeleton("N [_ V] V")
    >>> sentence = realise(tree, bare_example(tree))
    >>> sentence.head_final
    ('the', 'blinks', 'which', 'aardvark', 'arrives')
    >>> predicted_parts_of_speech(sentence)
    ('determiner', 'verb', 'relativizer', 'noun', 'verb')
    """
    return tuple(PARTS_OF_SPEECH[kind] for kind, _ in sentence.head_final_tokens)
