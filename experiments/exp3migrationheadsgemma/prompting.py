"""The translation prompt of App. B.1 and Gemma's greedy answer to it; shared by the patching runs and Table 5.

The prompt is the user turn of ``config.USER_PROMPT`` in Gemma's chat template with the generation prompt added::

    <bos><start_of_turn>user
    Translate the following sentence from English to Japanese. Output only the translation: the dog chases the cat<end_of_turn>
    <start_of_turn>model
    [ANSWER PREFIX]

For Table 5 the answer prefix is empty and the model writes greedily until ``<end_of_turn>`` (or the token limit).
For patching the prefix is the model's own greedy translation up to, not including, the word being predicted
(``patching.patch_target``).
"""

from __future__ import annotations

import datetime
import platform

import numpy as np
import tokenizers
import torch
import transformers

from experiments.exp3migrationheadsgemma.config import END_OF_TURN, MODEL_DTYPE, MODEL_ID, MODEL_REVISION, SPACE, USER_PROMPT
from experiments.exp3migrationheadsgemma.constructions import FrameSentence
from experiments.exp3migrationheadsgemma.stimuli import Language, Sentence


def load_model(device: str) -> tuple[torch.nn.Module, transformers.PreTrainedTokenizerBase]:
    """Load Gemma-3-4b-it and its tokenizer at the pinned revision.

    Needs the gated model in the Hugging Face cache (``HF_HOME``) or a token with access to it, and about 20 GB of
    memory on ``device`` in float32.

    Parameters
    ----------
    device : str
        ``"cuda"`` for the paper's runs; passed to ``from_pretrained`` as ``device_map``.

    Returns
    -------
    tuple[torch.nn.Module, transformers.PreTrainedTokenizerBase]
        The model in evaluation mode and its tokenizer.

    Examples
    --------
    >>> model, tokenizer = load_model("cuda")  # doctest: +SKIP
    >>> model.config.text_config.num_hidden_layers  # doctest: +SKIP
    34
    """
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=getattr(torch, MODEL_DTYPE),
                                                              device_map=device)
    return model.eval(), tokenizer


def user_message(language: Language, english: str) -> str:
    """The user turn for one English sentence.

    Parameters
    ----------
    language : Language
    english : str
        Lower case, no final period.

    Returns
    -------
    str

    Examples
    --------
    >>> from experiments.exp3migrationheadsgemma.stimuli import JAPANESE
    >>> user_message(JAPANESE, "the dog chases the cat")
    'Translate the following sentence from English to Japanese. Output only the translation: the dog chases the cat'
    """
    return USER_PROMPT.format(language=language.name, english=english)


def encode(tokenizer: transformers.PreTrainedTokenizerBase, language: Language,
           sentence: Sentence | FrameSentence) -> tuple[list[int], list[int], list[int]]:
    """Token ids of the chat prompt for one sentence, and where its English words and the template after them are.

    Parameters
    ----------
    tokenizer : transformers.PreTrainedTokenizerBase
        Gemma's tokenizer.
    language : Language
    sentence : Sentence | FrameSentence

    Returns
    -------
    tuple[list[int], list[int], list[int]]
        The ids up to and including the generation prompt; the positions of the English words (one token each,
        asserted); the positions from ``<end_of_turn>`` to the end of the prompt.

    Examples
    --------
    >>> ids, english, template = encode(tokenizer, JAPANESE, Sentence("dog", "chases", "cat"))  # doctest: +SKIP
    >>> len(ids), english, template  # doctest: +SKIP
    (28, [18, 19, 20, 21, 22], [23, 24, 25, 26, 27])
    """
    text = tokenizer.apply_chat_template([{"role": "user", "content": user_message(language, sentence.english)}],
                                         tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    end = ids.index(tokenizer.convert_tokens_to_ids(END_OF_TURN))
    english = list(range(end - len(sentence.words), end))
    pieces = tokenizer.convert_ids_to_tokens([ids[p] for p in english])
    assert pieces == [SPACE + word for word in sentence.words], f"English words are not one token each: {pieces}"
    return ids, english, list(range(end, len(ids)))


@torch.no_grad()
def greedy_answer(model: torch.nn.Module, tokenizer: transformers.PreTrainedTokenizerBase, ids: list[int],
                  max_new_tokens: int) -> list[int]:
    """The model's greedy answer to a prompt, up to (not including) ``<end_of_turn>``.

    Parameters
    ----------
    model : torch.nn.Module
        Gemma (:func:`load_model`).
    tokenizer : transformers.PreTrainedTokenizerBase
        Its tokenizer.
    ids : list[int]
        Prompt ids from :func:`encode`.
    max_new_tokens : int
        Length limit; an answer of exactly this length did not reach ``<end_of_turn>``.

    Returns
    -------
    list[int]
        Generated token ids.

    Examples
    --------
    >>> ids = encode(tokenizer, JAPANESE, Sentence("dog", "chases", "cat"))[0]  # doctest: +SKIP
    >>> tokenizer.decode(greedy_answer(model, tokenizer, ids, 16))  # doctest: +SKIP
    '犬が猫を追いかける。\\n'
    """
    prompt = torch.tensor([ids], device=model.device)
    out = model.generate(input_ids=prompt, max_new_tokens=max_new_tokens, do_sample=False)[0, len(ids):].tolist()
    stop = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    return out[:out.index(stop)] if stop in out else out


def run_info(device: str, **settings: object) -> dict[str, object]:
    """What a GPU run records next to its output: date, model revision, library versions and its own settings.

    Parameters
    ----------
    device : str
        The ``--device`` of the run.
    **settings : object
        Settings of the run (seed, counts, ...), stored as given.

    Returns
    -------
    dict[str, object]
        JSON-serialisable. ``model_revision`` is the commit passed to ``from_pretrained`` (``config.MODEL_REVISION``),
        which is the commit the weights and the tokenizer are loaded from.

    Examples
    --------
    >>> info = run_info("cpu", seed=0)
    >>> info["model_id"], info["model_revision"] == MODEL_REVISION, info["seed"], info["torch"] == torch.__version__
    ('google/gemma-3-4b-it', True, 0, True)
    """
    on_gpu = device.startswith("cuda") and torch.cuda.is_available()
    return {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": MODEL_DTYPE,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "numpy": np.__version__,
        **settings,
    }
