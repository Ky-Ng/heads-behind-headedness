"""The model of paper Sec 3.2: a small GPT-2 with untied embeddings, its initialisation, and its checkpoint files.

"The model architecture has hidden size 256, MLP dimension 1024, no dropout, and untied embeddings and
unembedding weights." The sweep behind "Training Results" trained two architectures, 4 layers with 2 heads
(the paper's model) and 4 layers with 4 heads. Both are Hugging Face ``GPT2LMHeadModel``s with learned
absolute position embeddings. The vocabulary (271 tokens) and the size of the position table (189) come from
the grammar (``grammar.vocab.VOCAB``, ``grammar.datasets.N_POSITIONS``).

A run seed sets the initial weights and nothing else: :func:`build_model` seeds torch and constructs the
model, exactly as the research code did, so the initial weights of a seed are those of the paper's runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from grammar.datasets import N_POSITIONS
from grammar.vocab import BOS, BOS_ID, PAD, PAD_ID, SEP, VOCAB
from training.config import D_MLP, D_MODEL, DROPOUT, N_HEADS, N_LAYER, PAPER_N_HEAD, TIE_EMBEDDINGS


@dataclass(frozen=True)
class Architecture:
    """Size of a GPT-2 model of Sec 3.2.

    Parameters
    ----------
    n_layer : int
        Transformer blocks.
    n_head : int
        Attention heads per block; has to divide ``d_model``.
    d_model : int
        Width of the residual stream; 256 in every model of the paper.
    d_mlp : int
        Hidden width of the MLPs; 1024 in every model of the paper.

    Examples
    --------
    >>> Architecture(4, 2).name
    'gpt2-4l2h256d'
    >>> Architecture(4, 2) == PAPER_ARCHITECTURE
    True
    """

    n_layer: int
    n_head: int
    d_model: int = D_MODEL
    d_mlp: int = D_MLP

    @property
    def name(self) -> str:
        """Name of the architecture in folder names: ``gpt2-<layers>l<heads>h<width>d``.

        Returns
        -------
        str

        Examples
        --------
        >>> Architecture(4, 4).name
        'gpt2-4l4h256d'
        """
        return f"gpt2-{self.n_layer}l{self.n_head}h{self.d_model}d"


PAPER_ARCHITECTURE: Architecture = Architecture(N_LAYER, PAPER_N_HEAD)
"""The architecture of the paper's model: 4 layers, 2 heads, width 256, MLP 1024 (Sec 3.2)."""

ARCHITECTURES: Mapping[str, Architecture] = MappingProxyType(
    {architecture.name: architecture for architecture in (Architecture(N_LAYER, n_head) for n_head in N_HEADS)}
)
"""Name -> architecture for the two architectures of the sweep, ``gpt2-4l2h256d`` (the paper's) and
``gpt2-4l4h256d``. Both have the same parameter shapes, so the same seed gives both the same initial weights."""


def gpt2_config(architecture: Architecture = PAPER_ARCHITECTURE) -> GPT2Config:
    """The Hugging Face configuration of a model of Sec 3.2.

    Everything the paper does not state is the default of ``GPT2Config``: activation ``gelu_new``, layer-norm
    epsilon 1e-5, initialiser range 0.02.

    Parameters
    ----------
    architecture : Architecture

    Returns
    -------
    GPT2Config
        Vocabulary of 271 tokens, 189 positions, no dropout, untied embeddings, ``<pad>`` 0, ``<bos>`` 1 and
        no end-of-sequence token.

    Examples
    --------
    >>> config = gpt2_config()
    >>> config.n_layer, config.n_head, config.n_embd, config.n_inner, config.vocab_size, config.n_positions
    (4, 2, 256, 1024, 271, 189)
    >>> config.tie_word_embeddings, config.resid_pdrop, config.eos_token_id, config.activation_function
    (False, 0.0, None, 'gelu_new')
    """
    return GPT2Config(
        vocab_size=len(VOCAB),
        n_positions=N_POSITIONS,
        n_embd=architecture.d_model,
        n_layer=architecture.n_layer,
        n_head=architecture.n_head,
        n_inner=architecture.d_mlp,
        resid_pdrop=DROPOUT,
        embd_pdrop=DROPOUT,
        attn_pdrop=DROPOUT,
        tie_word_embeddings=TIE_EMBEDDINGS,
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        eos_token_id=None,
    )


def build_model(architecture: Architecture = PAPER_ARCHITECTURE, seed: int = 42) -> GPT2LMHeadModel:
    """A freshly initialised model: torch is seeded with the run seed, then the model is constructed.

    Parameters
    ----------
    architecture : Architecture
    seed : int
        Run seed (``config.SEEDS``).

    Returns
    -------
    GPT2LMHeadModel
        On the CPU, in evaluation mode (the state Hugging Face constructs it in).

    Examples
    --------
    >>> model = build_model(seed=42)
    >>> sum(p.numel() for p in model.parameters())
    3346688
    >>> model.lm_head.weight is model.transformer.wte.weight
    False
    >>> bool((build_model(seed=42).lm_head.weight == model.lm_head.weight).all())
    True
    """
    torch.manual_seed(seed)
    return GPT2LMHeadModel(gpt2_config(architecture))


def build_tokenizer() -> PreTrainedTokenizerFast:
    """The word-level tokenizer saved next to every checkpoint: one token per whitespace-separated word.

    It does not add ``<bos>`` or ``<sep>``; the trainer and the experiments build their sequences from
    ``grammar.vocab`` and never call it. It is written so that a checkpoint folder is a complete Hugging Face
    model folder, with the same files as the paper's checkpoint.

    Returns
    -------
    PreTrainedTokenizerFast

    Notes
    -----
    The ``tokenizer.json`` it writes names an unknown-word token ``<unk>`` that is not in its vocabulary (the
    ``tokenizers`` library fills the name in when none is given). The paper's checkpoint has the same entry.
    Encoding a word outside the vocabulary therefore raises an error instead of returning an id.

    Examples
    --------
    >>> tokenizer = build_tokenizer()
    >>> tokenizer("the dog chases cats")["input_ids"] == VOCAB.encode(["the", "dog", "chases", "cats"])
    True
    >>> tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.sep_token_id, tokenizer.eos_token_id
    (0, 1, 2, None)
    """
    tokenizer = Tokenizer(models.WordLevel({token: i for i, token in enumerate(VOCAB.tokens)}, unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token=BOS, pad_token=PAD, sep_token=SEP, model_max_length=N_POSITIONS
    )


def save_checkpoint(model: GPT2LMHeadModel, folder: Path) -> Path:
    """Write a checkpoint folder: the model (``config.json``, ``model.safetensors``) and the tokenizer.

    Parameters
    ----------
    model : GPT2LMHeadModel
    folder : Path
        Created if missing.

    Returns
    -------
    Path
        ``folder``. ``GPT2LMHeadModel.from_pretrained(folder)`` loads the model back.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     folder = save_checkpoint(build_model(Architecture(1, 1, 8, 16), seed=0), Path(tmp) / "step000000")
    ...     sorted(path.name for path in folder.iterdir())
    ['config.json', 'generation_config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json']
    """
    model.save_pretrained(folder)
    build_tokenizer().save_pretrained(folder)
    return folder
