"""The training objective of paper Sec 3.2: next-token cross-entropy on the head-initial and head-final words.

"We optimize cross-entropy loss on both head-initial English and head-final Zapanese tokens. We exclude
``<sep>`` [...] from loss computation." The model reads a sequence ``<bos> head-initial <sep> head-final`` and
predicts every next token. The loss of a batch is the mean of the cross-entropy over all positions whose
target is a word, of either side, pooled over the batch; positions whose target is ``<sep>`` or padding do not
count. There is no end-of-sequence token, so nothing else is excluded.

"Since GPT-2 uses learned positional embeddings, we randomly shift the sequences": position ``p`` of a
sequence with offset ``k`` gets position id ``p + k`` (:func:`model_inputs`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from grammar.vocab import PAD_ID, SEP_ID

if TYPE_CHECKING:  # only named in annotations; importing it loads all of transformers' GPT-2 code
    from transformers import GPT2LMHeadModel


def model_inputs(
    ids: Int[Tensor, "batch sequence"], offsets: Int[Tensor, "batch"], n_positions: int,
) -> tuple[Int[Tensor, "batch position"], Bool[Tensor, "batch position"], Int[Tensor, "batch position"]]:
    """What the model is given for a batch of padded sequences: all tokens but the last, a padding mask, shifted positions.

    Parameters
    ----------
    ids : Int[Tensor, "batch sequence"]
        Padded token ids (``batches.encode``).
    offsets : Int[Tensor, "batch"]
        Position offset of every sequence.
    n_positions : int
        Size of the model's position table.

    Returns
    -------
    input_ids : Int[Tensor, "batch position"]
        ``ids`` without the last token; ``position = sequence - 1``.
    attention_mask : Bool[Tensor, "batch position"]
        ``False`` at padding.
    position_ids : Int[Tensor, "batch position"]
        ``position + offset``. The padded length plus a large offset can exceed the table, so ids are capped
        at ``n_positions - 1``; only padding is ever capped, and padding is masked from attention and from the
        loss.

    Examples
    --------
    >>> ids = torch.tensor([[1, 26, 190, 2, 26, 190, 0, 0]])
    >>> input_ids, attention_mask, position_ids = model_inputs(ids, torch.tensor([50]), n_positions=56)
    >>> input_ids.tolist(), attention_mask.tolist()
    ([[1, 26, 190, 2, 26, 190, 0]], [[True, True, True, True, True, True, False]])
    >>> position_ids.tolist()
    [[50, 51, 52, 53, 54, 55, 55]]
    """
    input_ids = ids[:, :-1]
    position_ids = (torch.arange(input_ids.shape[1], device=ids.device)[None, :] + offsets[:, None]).clamp_(
        max=n_positions - 1)
    return input_ids, input_ids != PAD_ID, position_ids


def word_masks(
    ids: Int[Tensor, "batch sequence"],
) -> tuple[Bool[Tensor, "batch sequence"], Bool[Tensor, "batch sequence"]]:
    """Which tokens of padded sequences are head-initial words and which are head-final words.

    Parameters
    ----------
    ids : Int[Tensor, "batch sequence"]

    Returns
    -------
    head_initial : Bool[Tensor, "batch sequence"]
        ``True`` at the words before ``<sep>``.
    head_final : Bool[Tensor, "batch sequence"]
        ``True`` at the words after ``<sep>``. ``<bos>``, ``<sep>`` and ``<pad>`` are in neither mask.

    Examples
    --------
    >>> head_initial, head_final = word_masks(torch.tensor([[1, 26, 190, 2, 26, 190, 0, 0]]))
    >>> head_initial.int().tolist(), head_final.int().tolist()
    ([[0, 1, 1, 0, 0, 0, 0, 0]], [[0, 0, 0, 0, 1, 1, 0, 0]])
    """
    is_word = ids > SEP_ID          # the special tokens have the ids 0, 1 and 2
    after_sep = (ids == SEP_ID).cumsum(dim=1) > 0
    return is_word & ~after_sep, is_word & after_sep


def token_losses(
    model: GPT2LMHeadModel, ids: Int[Tensor, "batch sequence"], offsets: Int[Tensor, "batch"],
) -> tuple[Float[Tensor, "batch position"], Float[Tensor, "batch position vocab"]]:
    """Cross-entropy of every next-token prediction of a batch, the gold prefix given (teacher forcing).

    Parameters
    ----------
    model : GPT2LMHeadModel
    ids : Int[Tensor, "batch sequence"]
    offsets : Int[Tensor, "batch"]

    Returns
    -------
    per_token : Float[Tensor, "batch position"]
        Loss at position ``p`` for predicting ``ids[:, p + 1]``; ``position = sequence - 1``.
    logits : Float[Tensor, "batch position vocab"]

    Examples
    --------
    >>> from training.model import Architecture, build_model
    >>> model = build_model(Architecture(1, 1, 8, 16), seed=0)
    >>> ids = torch.tensor([[1, 26, 190, 2, 26, 190, 0, 0]])
    >>> per_token, logits = token_losses(model, ids, torch.tensor([3]))
    >>> tuple(per_token.shape), tuple(logits.shape)
    ((1, 7), (1, 7, 271))
    """
    input_ids, attention_mask, position_ids = model_inputs(ids, offsets, model.config.n_positions)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids).logits
    targets = ids[:, 1:]
    per_token = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).reshape(targets.shape)
    return per_token, logits


def loss_mask(ids: Int[Tensor, "batch sequence"]) -> Bool[Tensor, "batch position"]:
    """The positions that count in the training loss: those whose target is a word of either side.

    Parameters
    ----------
    ids : Int[Tensor, "batch sequence"]

    Returns
    -------
    Bool[Tensor, "batch position"]
        Aligned with ``token_losses``: entry ``p`` is about the prediction of ``ids[:, p + 1]``. ``False`` where
        that target is ``<sep>`` or padding.

    Examples
    --------
    >>> loss_mask(torch.tensor([[1, 26, 190, 2, 26, 190, 0, 0]])).int().tolist()
    [[1, 1, 0, 1, 1, 0, 0]]
    """
    head_initial, head_final = word_masks(ids)
    return (head_initial | head_final)[:, 1:]


def masked_mean(per_token: Float[Tensor, "batch position"], mask: Bool[Tensor, "batch position"]) -> Float[Tensor, ""]:
    """Mean of the per-token losses over the masked positions of the whole batch.

    Every counted position has the same weight, so a longer sentence contributes more terms than a shorter one.

    Parameters
    ----------
    per_token : Float[Tensor, "batch position"]
    mask : Bool[Tensor, "batch position"]

    Returns
    -------
    Float[Tensor, ""]

    Notes
    -----
    On a CPU or a CUDA device the masked values are gathered with boolean indexing and summed, as in the
    research code, so that the loss is bit-identical to it. On Apple's MPS device boolean indexing runs
    ``nonzero``, which synchronises and takes about half a second per call on this batch size; there the
    values outside the mask are zeroed and the whole tensor is summed instead. The two differ only in the
    order of a float32 summation, i.e. in the last bits of the loss.

    Examples
    --------
    >>> per_token = torch.tensor([[1.0, 2.0, 4.0], [3.0, 8.0, 8.0]])
    >>> masked_mean(per_token, torch.tensor([[True, False, True], [True, False, False]])).item()
    2.6666667461395264
    """
    if per_token.device.type == "mps":
        return torch.where(mask, per_token, torch.zeros((), dtype=per_token.dtype, device=per_token.device)).sum() / mask.sum()
    return per_token[mask].sum() / mask.sum()


def training_loss(
    model: GPT2LMHeadModel, ids: Int[Tensor, "batch sequence"], offsets: Int[Tensor, "batch"],
) -> tuple[Float[Tensor, ""], Float[Tensor, "batch position"]]:
    """The loss of Sec 3.2 for one batch, and the per-token losses it is the mean of.

    Parameters
    ----------
    model : GPT2LMHeadModel
    ids : Int[Tensor, "batch sequence"]
    offsets : Int[Tensor, "batch"]

    Returns
    -------
    loss : Float[Tensor, ""]
        Mean cross-entropy over the positions of :func:`loss_mask`.
    per_token : Float[Tensor, "batch position"]

    Examples
    --------
    >>> from training.model import Architecture, build_model
    >>> model = build_model(Architecture(1, 1, 8, 16), seed=0)
    >>> ids = torch.tensor([[1, 26, 190, 2, 26, 190, 0, 0]])
    >>> loss, per_token = training_loss(model, ids, torch.tensor([0]))
    >>> bool(loss == per_token[0, [0, 1, 3, 4]].mean())
    True
    """
    per_token, _ = token_losses(model, ids, offsets)
    return masked_mean(per_token, loss_mask(ids)), per_token
