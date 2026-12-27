"""Loading the paper's trained model for activation patching (Sec 3.2 model, Sec 3.3 method).

The model of the mechanistic experiments is the seed-42 run at step 75,000: GPT-2 architecture, 4 layers,
2 heads, hidden size 256 (Sec 3.2). :func:`checkpoint_dir` finds its folder and :func:`load_bridge` wraps the
Hugging Face model in a TransformerLens ``TransformerBridge``, which gives every activation a hook name
(``blocks.L.hook_resid_post``, ``blocks.L.attn.hook_z``, ...).

TransformerLens 4 wraps the Hugging Face module and does not convert its weights. In compatibility mode
with ``no_processing=True`` the hooked activations are the trained model's own values: nothing is folded or
centred. :func:`load_bridge` checks this by comparing the bridge's logits with those of a second, unwrapped
copy of the model.

The bridge asks for a Hugging Face tokenizer when it is built. :func:`word_level_tokenizer` makes one from
``grammar.vocab.VOCAB`` for that purpose only; all encoding in this repository is ``VOCAB.encode``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from jaxtyping import Float, Int
from torch import Tensor

from grammar.datasets import EVAL_OFFSETS
from grammar.vocab import BOS, PAD, VOCAB, sequence

if TYPE_CHECKING:  # imported inside the functions: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge
    from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast

HUB_REPO: str = "kylelovesllms/translation-syntax-rc_ladder_who_00_22_21_12_02-75000"
"""Hugging Face Hub repository of the training runs of the paper's experiment, one folder per run (architecture and
seed), each with a checkpoint every 5,000 steps. :func:`checkpoint_dir` downloads the paper's checkpoint from it
only when it is not on disk; :func:`hub_checkpoint` fetches the others."""

HUB_SUBFOLDER: str = "gpt2-4l2h256d-s42/checkpoints/step075000"
"""Folder of the paper's checkpoint inside :data:`HUB_REPO`: the run with 4 layers, 2 heads, hidden size 256 and
seed 42, its checkpoint at step 75,000."""

LOCAL_CHECKPOINT: Path = Path(__file__).resolve().parents[2] / "artifacts" / "checkpoints" / "gpt2-4l2h256d-s42" / "step075000"
"""Where the paper's checkpoint is looked for on disk: ``artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/``
under the repository root, holding ``config.json`` and ``model.safetensors``. ``artifacts/`` is not tracked."""

PROBE: tuple[str, ...] = tuple(sequence(("the", "dog", "chases", "this", "cat"), ("the", "dog", "this", "cat", "chases")))
"""The sequence on which :func:`load_bridge` compares the bridge with the Hugging Face model: the example
sentence of Fig 3 with its head-final translation."""

MAX_LOGIT_GAP: float = 1e-3
"""Largest absolute logit difference between the bridge and the Hugging Face model that :func:`load_bridge`
accepts. The two compute attention with different float32 kernels and differ by 1e-5 to 1e-4 on the paper's
checkpoint; with TransformerLens's default weight processing they differ by about 20."""


def checkpoint_dir(checkpoint: Path | None = None) -> Path:
    """The folder of the checkpoint to load.

    Parameters
    ----------
    checkpoint : Path, optional
        A folder with ``config.json`` and ``model.safetensors``. Default: the paper's checkpoint, from
        :data:`LOCAL_CHECKPOINT` when it is on disk, otherwise downloaded from :data:`HUB_REPO` into the
        Hugging Face cache.

    Returns
    -------
    Path

    Raises
    ------
    FileNotFoundError
        When ``checkpoint`` is given and holds no ``config.json``.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _ = (Path(tmp) / "config.json").write_text("{}")
    ...     print(checkpoint_dir(Path(tmp)) == Path(tmp))
    True
    >>> checkpoint_dir().name  # doctest: +SKIP
    'step075000'
    """
    if checkpoint is not None:
        if not (Path(checkpoint) / "config.json").is_file():
            raise FileNotFoundError(f"no config.json in {checkpoint}")
        return Path(checkpoint)
    if (LOCAL_CHECKPOINT / "config.json").is_file():
        return LOCAL_CHECKPOINT
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(HUB_REPO, allow_patterns=[f"{HUB_SUBFOLDER}/*"])) / HUB_SUBFOLDER


def hub_checkpoint(seed: int, step: int = 75_000, architecture: str = "gpt2-4l2h256d") -> Path:
    """The folder of another checkpoint of the paper's training experiment, downloaded from the Hub when needed.

    The Hub repository holds every run of the paper's mixture (seeds 42 to 46, both architectures) with a checkpoint
    every 5,000 steps. This is how the seed-robustness analysis reaches the runs the paper did not analyse.

    Parameters
    ----------
    seed : int
    step : int
        Optimiser step of the checkpoint; a multiple of 5,000 up to 75,000.
    architecture : str
        ``gpt2-4l2h256d`` (the paper's) or ``gpt2-4l4h256d``.

    Returns
    -------
    Path
        A folder with ``config.json`` and ``model.safetensors``, inside the Hugging Face cache.

    Examples
    --------
    >>> hub_checkpoint(43, 5_000).parts[-3:]  # doctest: +SKIP
    ('gpt2-4l2h256d-s43', 'checkpoints', 'step005000')
    """
    from huggingface_hub import snapshot_download

    subfolder = f"{architecture}-s{seed}/checkpoints/step{step:06d}"
    return Path(snapshot_download(HUB_REPO, allow_patterns=[f"{subfolder}/*"])) / subfolder


def load_hf(checkpoint: Path | None = None, device: str = "cpu", attn_implementation: str | None = None) -> GPT2LMHeadModel:
    """The checkpoint as a plain Hugging Face ``GPT2LMHeadModel`` in evaluation mode.

    Parameters
    ----------
    checkpoint : Path, optional
        See :func:`checkpoint_dir`.
    device : str
    attn_implementation : str, optional
        The attention kernel, passed to ``from_pretrained``. Default: the library's choice (scaled dot product),
        which does not return attention probabilities; ``"eager"`` does (``attentionvis.patterns.load_eager``).

    Returns
    -------
    GPT2LMHeadModel

    Examples
    --------
    >>> config = load_hf().config  # doctest: +SKIP
    >>> config.n_layer, config.n_head, config.n_embd, config.vocab_size, config.n_positions  # doctest: +SKIP
    (4, 2, 256, 271, 189)
    >>> load_hf(attn_implementation="eager").config._attn_implementation  # doctest: +SKIP
    'eager'
    """
    from transformers import GPT2LMHeadModel

    kernel = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    return GPT2LMHeadModel.from_pretrained(checkpoint_dir(checkpoint), **kernel).to(device).eval()


def word_level_tokenizer(name_or_path: str) -> PreTrainedTokenizerFast:
    """A Hugging Face tokenizer over ``grammar.vocab.VOCAB``, in the form TransformerLens accepts when it builds a bridge.

    Parameters
    ----------
    name_or_path : str
        Recorded as the tokenizer's origin; TransformerLens reads it.

    Returns
    -------
    PreTrainedTokenizerFast
        Splits on whitespace and maps each word to its id in ``VOCAB``. It adds no ``<bos>``.

    Examples
    --------
    >>> tokenizer = word_level_tokenizer("toy")
    >>> tokenizer.encode("<bos> the dog <sep>") == VOCAB.encode(["<bos>", "the", "dog", "<sep>"])
    True
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    core = Tokenizer(models.WordLevel({token: index for index, token in enumerate(VOCAB.tokens)}, unk_token=PAD))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, pad_token=PAD, bos_token=BOS, unk_token=PAD,
                                        name_or_path=name_or_path)
    tokenizer.init_kwargs["name_or_path"] = name_or_path
    # TransformerLens reads this flag while building the bridge and then keeps the tokenizer it was given
    # instead of fetching one by name. Encoding is unaffected.
    tokenizer.init_kwargs["add_bos_token"] = True
    return tokenizer


def position_ids(ids: Int[Tensor, "batch seq"], offset: int) -> dict[str, Tensor]:
    """Keyword arguments that run a batch at a position offset.

    The models are trained on sequences shifted by a random offset and evaluated at offsets 0, 50 and 99
    (Sec 3.2). The bridge passes unknown keyword arguments on to the Hugging Face module, so
    ``bridge(ids, **position_ids(ids, offset))`` places the sequence at positions ``offset .. offset + seq - 1``.
    The patching experiments of Sec 4 run at offset 0.

    Parameters
    ----------
    ids : Int[Tensor, "batch seq"]
    offset : int

    Returns
    -------
    dict[str, Tensor]
        ``{"position_ids": Int[Tensor, "batch seq"]}``; empty for offset 0, the model's default positions.

    Examples
    --------
    >>> position_ids(torch.zeros(2, 3, dtype=torch.long), 0)
    {}
    >>> position_ids(torch.zeros(1, 3, dtype=torch.long), 5)["position_ids"].tolist()
    [[5, 6, 7]]
    """
    if offset == 0:
        return {}
    positions = (torch.arange(ids.shape[1], device=ids.device) + offset)[None, :].expand(ids.shape[0], -1)
    return {"position_ids": positions}


@torch.no_grad()
def hf_logits(model: GPT2LMHeadModel, ids: Int[Tensor, "batch seq"], offset: int = 0) -> Float[Tensor, "batch seq vocab"]:
    """Logits of the plain Hugging Face model at a position offset.

    Parameters
    ----------
    model : GPT2LMHeadModel
        From :func:`load_hf`.
    ids : Int[Tensor, "batch seq"]
        Sequences of one length, without padding.
    offset : int
        Added to every position.

    Returns
    -------
    Float[Tensor, "batch seq vocab"]

    Examples
    --------
    >>> ids = torch.tensor([VOCAB.encode(PROBE)])
    >>> logits = hf_logits(load_hf(), ids)  # doctest: +SKIP
    >>> VOCAB.decode(logits[0, 6:11].argmax(-1).tolist())  # the head-final side, predicted from <sep> on  # doctest: +SKIP
    ['the', 'dog', 'this', 'cat', 'chases']
    """
    device = next(model.parameters()).device
    ids = ids.to(device)
    return model(input_ids=ids, **position_ids(ids, offset)).logits


@torch.no_grad()
def logit_gap(bridge: TransformerBridge, model: GPT2LMHeadModel, ids: Int[Tensor, "batch seq"], offset: int = 0) -> float:
    """Largest absolute difference between the logits of the bridge and of a plain Hugging Face model.

    Parameters
    ----------
    bridge : TransformerBridge
    model : GPT2LMHeadModel
        A copy of the model that no bridge wraps (:func:`load_hf`). The module inside a bridge is routed
        through the bridge's own attention code and would compare equal to it trivially.
    ids : Int[Tensor, "batch seq"]
    offset : int
        Position offset of both runs.

    Returns
    -------
    float

    Examples
    --------
    >>> ids = torch.tensor([VOCAB.encode(PROBE)])
    >>> logit_gap(load_bridge(), load_hf(), ids, offset=50) < 1e-4  # doctest: +SKIP
    True
    """
    device = next(bridge.parameters()).device
    ids = ids.to(device)
    return float((bridge(ids, **position_ids(ids, offset)) - hf_logits(model, ids, offset)).abs().max())


def load_bridge(checkpoint: Path | None = None, device: str = "cpu") -> TransformerBridge:
    """The checkpoint as a TransformerLens ``TransformerBridge`` whose activations are the trained model's own.

    Parameters
    ----------
    checkpoint : Path, optional
        See :func:`checkpoint_dir`.
    device : str

    Returns
    -------
    TransformerBridge
        In evaluation mode. Its ``hook_dict`` holds the hook names used in this package:
        ``blocks.L.hook_resid_pre``, ``blocks.L.hook_resid_post``, ``blocks.L.attn.hook_z``.

    Raises
    ------
    RuntimeError
        When the bridge's logits differ from the Hugging Face model's by more than :data:`MAX_LOGIT_GAP` on
        :data:`PROBE` at one of the evaluation offsets 0, 50, 99.

    Examples
    --------
    >>> bridge = load_bridge()  # doctest: +SKIP
    >>> bridge.cfg.n_layers, bridge.cfg.n_heads, "blocks.3.attn.hook_z" in bridge.hook_dict  # doctest: +SKIP
    (4, 2, True)
    """
    from transformer_lens import TransformerBridge

    folder = checkpoint_dir(checkpoint)
    bridge = TransformerBridge.boot_transformers(str(folder), device=device, tokenizer=word_level_tokenizer(str(folder)),
                                                 hf_model=load_hf(folder, device))
    # HookedTransformer hook names without HookedTransformer's weight processing. The default folds layer norm
    # and centres the writing and unembedding weights in place on the Hugging Face module, which changes
    # every residual value and every logit.
    bridge.enable_compatibility_mode(no_processing=True)
    bridge.eval()
    reference, ids = load_hf(folder, device), torch.tensor([VOCAB.encode(PROBE)])
    for offset in EVAL_OFFSETS:
        gap = logit_gap(bridge, reference, ids, offset)
        if gap > MAX_LOGIT_GAP:
            raise RuntimeError(f"bridge and Hugging Face logits differ by {gap:.3g} at position offset {offset}")
    return bridge
