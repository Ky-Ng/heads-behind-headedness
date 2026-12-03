"""Residual-stream patching of Gemma-3-4b-it on English to Japanese / Korean translation (Sec 6, App. B.3, Figs 9-11).

For one language: translate candidate ``the N V the N`` sentences greedily, keep the valid ones, pair them into 32
original / counterfactual pairs, and for each prediction target (matrix subject, matrix object, matrix verb) patch
the counterfactual run's residual stream into the original run at every layer and every position from the English
sentence to the prediction position. Import-only; ``run_patching.py`` is the command.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor, nn

from experiments.exp3migrationheadsgemma.config import COLUMN_KINDS, N_PREFILL, SEED, SELECTION_MAX_NEW_TOKENS
from experiments.exp3migrationheadsgemma.prompting import encode, greedy_answer, run_info
from experiments.exp3migrationheadsgemma.result import PatchingResult
from experiments.exp3migrationheadsgemma.stimuli import LANGUAGES, Language, Sentence, candidate_sentences, draw_pairs, follows_template
from residualpatching.hf_patch import patch_grid, run_with_cache

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def result_path(folder: Path, key: str, target: str) -> Path:
    """Where the result of one language and one prediction target is stored.

    Parameters
    ----------
    folder : Path
        ``config.PATCHING``, or its counterpart under ``config.SMOKE``.
    key : str
        Key of ``stimuli.LANGUAGES``.
    target : str
        Key of ``config.N_PREFILL``.

    Returns
    -------
    Path

    Examples
    --------
    >>> result_path(Path("results/patching"), "korean", "object_noun").as_posix()
    'results/patching/korean/patching_object_noun.npz'
    """
    return folder / key / f"patching_{target}.npz"


def select_pairs(model: nn.Module, tokenizer: PreTrainedTokenizerBase, language: Language, n_pairs: int,
                 n_candidates: int) -> tuple[list[tuple[Sentence, Sentence]], dict[Sentence, list[int]], int]:
    """Translate the candidate sentences greedily, keep the valid ones, and pair them.

    Parameters
    ----------
    model : nn.Module
        Gemma (``prompting.load_model``).
    tokenizer : PreTrainedTokenizerBase
        Its tokenizer.
    language : Language
    n_pairs : int
        Pairs wanted (``config.N_PAIRS``); an ``AssertionError`` is raised when the valid sentences give fewer.
    n_candidates : int
        Random candidate sentences after the language's two examples (``config.N_CANDIDATES``).

    Returns
    -------
    tuple[list[tuple[Sentence, Sentence]], dict[Sentence, list[int]], int]
        The ``(original, counterfactual)`` pairs, the greedy answer ids of every valid sentence, and the number of
        candidates checked.

    Examples
    --------
    >>> pairs, answers, n = select_pairs(model, tokenizer, JAPANESE, 32, 400)  # doctest: +SKIP
    >>> len(pairs), pairs[0][0].english, pairs[0][1].english, len(answers), n  # doctest: +SKIP
    (32, 'the dog chases the cat', 'the fox watches the deer', 318, 402)
    """
    candidates = candidate_sentences(language, n_candidates, SEED)
    answers: dict[Sentence, list[int]] = {}
    for sentence in candidates:
        answer = greedy_answer(model, tokenizer, encode(tokenizer, language, sentence)[0], SELECTION_MAX_NEW_TOKENS)
        if follows_template(language, sentence, tokenizer.convert_ids_to_tokens(answer)):
            answers[sentence] = answer
    pairs = draw_pairs(language, list(answers), n_pairs)
    assert len(pairs) == n_pairs, f"{language.name}: only {len(pairs)} pairs from {len(answers)} valid of {len(candidates)} sentences"
    return pairs, answers, len(candidates)


def prefix_gap(original: Float[Tensor, "site seq d"], counterfactual: Float[Tensor, "site seq d"], first_difference: int) -> float:
    """Largest difference between two runs' streams before their first differing token, relative to the stream's size.

    The instruction tokens before the English sentence are the same in both prompts, so their streams must be equal
    and patching them cannot change anything; this measures it.

    Parameters
    ----------
    original, counterfactual : Float[Tensor, "site seq d"]
    first_difference : int
        Position of the first token that differs between the two prompts.

    Returns
    -------
    float

    Examples
    --------
    >>> a = torch.ones(2, 4, 3); b = a.clone(); b[:, 2:] = 5.0
    >>> prefix_gap(a, b, 2)
    0.0
    """
    a, b = original[:, :first_difference].float(), counterfactual[:, :first_difference].float()
    return float((a - b).abs().max() / a.abs().max())


def patch_target(model: nn.Module, tokenizer: PreTrainedTokenizerBase, key: str, target: str,
                 pairs: list[tuple[Sentence, Sentence]], answers: dict[Sentence, list[int]], n_candidates: int) -> PatchingResult:
    """Patch every site at every English, template and prefilled answer position for one prediction target.

    Both prompts of a pair are the chat prompt followed by the first ``config.N_PREFILL[target]`` tokens of the
    model's own greedy answer; the scored tokens are the next token of each answer. Checked for every pair: the two
    prompts are position-aligned, the two scored tokens differ, the model's top next token equals the greedy token
    in both runs, patching the last layer at the last position gives the counterfactual's logits, and patching the
    last layer anywhere else changes nothing.

    Parameters
    ----------
    model : nn.Module
        Gemma (``prompting.load_model``).
    tokenizer : PreTrainedTokenizerBase
        Its tokenizer.
    key : str
        Key of ``stimuli.LANGUAGES``.
    target : str
        Key of ``config.N_PREFILL``.
    pairs : list[tuple[Sentence, Sentence]]
        ``(original, counterfactual)`` pairs from :func:`select_pairs`.
    answers : dict[Sentence, list[int]]
        The greedy answer ids of every valid sentence, from :func:`select_pairs`.
    n_candidates : int
        Number of candidate sentences that were checked, from :func:`select_pairs`; stored in the result.

    Returns
    -------
    PatchingResult

    Examples
    --------
    >>> patch_target(model, tokenizer, "japanese", "matrix_verb", pairs, answers, 402).logits.shape  # doctest: +SKIP
    (32, 35, 14, 2)
    >>> patch_target(model, tokenizer, "japanese", "subject_noun", pairs, answers, 402).logits.shape  # doctest: +SKIP
    (32, 35, 10, 2)
    """
    language, n_prefill = LANGUAGES[key], N_PREFILL[target]
    rows: dict[str, list] = {name: [] for name in (
        "logits", "base", "counterfactual", "original_tokens", "counterfactual_tokens", "original_scored", "counterfactual_scored",
        "original_english", "counterfactual_english", "original_answer", "counterfactual_answer", "original_prompt",
        "counterfactual_prompt")}
    kinds, gap = None, 0.0
    for original, other in pairs:
        ids, layouts = [], []
        for sentence in (original, other):
            prompt, english, template = encode(tokenizer, language, sentence)
            ids.append(prompt + answers[sentence][:n_prefill])
            layouts.append((english, template))
        assert len(ids[0]) == len(ids[1]) and layouts[0] == layouts[1], "the two prompts are not position-aligned"
        english, template = layouts[0]
        prefilled = list(range(len(ids[0]) - n_prefill, len(ids[0])))
        positions = english + template + prefilled  # the last one is always the prediction position
        kinds = [COLUMN_KINDS[0]] * len(english) + [COLUMN_KINDS[1]] * len(template) + [COLUMN_KINDS[2]] * len(prefilled)
        scored = torch.tensor([answers[original][n_prefill], answers[other][n_prefill]], device=model.device)
        assert int(scored[0]) != int(scored[1]), "the two sentences have the same scored token"
        og, cf = (torch.tensor(x, device=model.device) for x in ids)
        og_stream, og_logits = run_with_cache(model, og[None])
        cf_stream, cf_logits = run_with_cache(model, cf[None])
        assert int(og_logits[0, -1].argmax()) == int(scored[0]) and int(cf_logits[0, -1].argmax()) == int(scored[1]), \
            "teacher-forced prediction differs from the greedy answer"
        gap = max(gap, prefix_gap(og_stream[:, 0], cf_stream[:, 0], english[1]))
        grid = patch_grid(model, og, cf_stream[:, 0], positions, scored)  # [site, column, 2]
        base, high = og_logits[0, -1, scored].float(), cf_logits[0, -1, scored].float()
        assert torch.allclose(grid[-1, -1], high, atol=1e-2), "last layer at the last position must give the counterfactual"
        assert torch.allclose(grid[-1, :-1], base.expand(len(positions) - 1, 2), atol=1e-2), "last layer elsewhere must be a no-op"
        rows["logits"].append(grid.cpu().numpy())
        rows["base"].append(base.cpu().numpy())
        rows["counterfactual"].append(high.cpu().numpy())
        for name, sentence, x in (("original", original, ids[0]), ("counterfactual", other, ids[1])):
            rows[f"{name}_tokens"].append(tokenizer.convert_ids_to_tokens([x[p] for p in positions]))
            rows[f"{name}_scored"].append(tokenizer.convert_ids_to_tokens(answers[sentence][n_prefill]))
            rows[f"{name}_english"].append(sentence.english)
            rows[f"{name}_answer"].append(tokenizer.decode(answers[sentence]))
            rows[f"{name}_prompt"].append(tokenizer.decode(x))
    return PatchingResult(language=key, target=target, kinds=np.array(kinds), n_candidates=n_candidates, n_valid=len(answers),
                          prefix_gap=gap, **{name: np.array(values) for name, values in rows.items()})


def run_info_path(result: Path) -> Path:
    """Where the run information of one result file is stored.

    Parameters
    ----------
    result : Path
        A path from :func:`result_path`.

    Returns
    -------
    Path
        Next to the result. One file per result, so that recomputing one target leaves the record of the others.

    Examples
    --------
    >>> run_info_path(Path("results/patching/korean/patching_object_noun.npz")).as_posix()
    'results/patching/korean/patching_object_noun_run_info.json'
    """
    return result.with_name(f"{result.stem}_run_info.json")


def patch_language(model: nn.Module, tokenizer: PreTrainedTokenizerBase, key: str, targets: list[str], folder: Path,
                   n_pairs: int, n_candidates: int, device: str) -> list[Path]:
    """Select the pairs of one language, patch the given prediction targets, and store each result with its run info.

    Parameters
    ----------
    model : nn.Module
        Gemma (``prompting.load_model``).
    tokenizer : PreTrainedTokenizerBase
        Its tokenizer.
    key : str
        Key of ``stimuli.LANGUAGES``.
    targets : list[str]
        Keys of ``config.N_PREFILL`` to run. The pairs are the same whichever targets are run.
    folder : Path
        Results go to ``folder/<key>/patching_<target>.npz``, each with ``patching_<target>_run_info.json`` next to it.
    n_pairs, n_candidates : int
        See :func:`select_pairs`.
    device : str
        Recorded in the run info.

    Returns
    -------
    list[Path]
        The ``.npz`` files written, in the order of ``targets``.

    Examples
    --------
    >>> paths = patch_language(model, tokenizer, "japanese", ["matrix_verb"], PATCHING, 32, 400, "cuda")  # doctest: +SKIP
    >>> [path.name for path in paths]  # doctest: +SKIP
    ['patching_matrix_verb.npz']
    """
    pairs, answers, n_checked = select_pairs(model, tokenizer, LANGUAGES[key], n_pairs, n_candidates)
    print(f"== {key}: {len(answers)} of {n_checked} sentences are valid", flush=True)
    for original, other in pairs:
        print(f"   {original.english:32s} | {other.english}", flush=True)
    paths = []
    for target in targets:
        result = patch_target(model, tokenizer, key, target, pairs, answers, n_checked)
        paths.append(result.save(result_path(folder, key, target)))
        info = run_info(device, language=key, target=target, seed=SEED, n_pairs=n_pairs, n_candidates=n_checked,
                        n_valid=len(answers))
        run_info_path(paths[-1]).write_text(json.dumps(info, indent=2) + "\n")
        print(f"   {target}: prefix gap {result.prefix_gap:.1e}; saved {paths[-1]}", flush=True)
    return paths
