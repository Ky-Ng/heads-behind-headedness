"""LogitDif (Sec 3.3) and the quantities the text, Table 2 and Fig 6 of Sec 4 are read from.

Everything here is computed from the logits that a ``PatchResult`` holds; no model is run.

**LogitDif** (:func:`logit_dif`). At a prediction position let ``y_og`` and ``y_cf`` be the next tokens of the
original and of the counterfactual, and for a run let ``d = logit[y_cf] - logit[y_og]`` at that position. Then

    LogitDif = (d_patched - d_original) / (d_counterfactual - d_original)

per pair: 0 when the patched run behaves like the unpatched original, 1 when it behaves like the unpatched
counterfactual. Sec 3.3 writes the same normalisation with "the top-logit value" of each run.

**Residual stream** (Sec 4.1). Fig 4 shows the mean and the spread of LogitDif over the pairs
(:func:`mean_std_over_pairs`). The statements of the text about where a word migrates, and that no other
position holds a copy of it, are rows of :func:`residual_positions`, which uses the rate at which a patch flips
the prediction to the counterfactual's token (:func:`iia`).

**Single heads** (Sec 4.2). :func:`head_positions` gives, per prediction position, the LogitDif of each head
set over the pairs (Fig 6); :func:`by_part_of_speech` pools the positions of several frames by part of speech
(Table 2).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float, Int

from grammar.vocab import SEP
from residualpatching.heads import HEAD_SETS, HeadPatchResult
from residualpatching.hf_patch import site_names
from residualpatching.patch import PatchResult, ResidualPatchResult

THRESHOLD: float = 0.5
"""A patch "flips" a prediction position when at least this fraction of the pairs predict the counterfactual's
token under it (:func:`iia`). Used for the migration site, the stored-copy test and the head labels."""

MIN_PAIRS: int = 16
"""Prediction positions with fewer correctly translated pairs are left out of :func:`by_part_of_speech`.
For the paper's checkpoint all 32 pairs of every frame are translated correctly, so none is left out."""

LABELS: tuple[str, ...] = ("h0", "h1", "either", "joint", "none")
"""The readings of a prediction position at one layer (:func:`head_label`), in reporting order."""


def gold_tokens(result: PatchResult) -> tuple[Int[np.ndarray, "pair prediction"], Int[np.ndarray, "pair prediction"]]:
    """The token after each prediction position, in the original and in the counterfactual.

    Parameters
    ----------
    result : PatchResult

    Returns
    -------
    tuple[Int[np.ndarray, "pair prediction"], Int[np.ndarray, "pair prediction"]]
        ``(y_og, y_cf)`` as token ids.

    Examples
    --------
    >>> result = PatchResult("F001", (), np.array([[1, 5, 9, 2, 5, 9]]), np.array([[1, 6, 8, 2, 6, 8]]), (3, 4), (1, 2),
    ...                      ("noun", "verb"), np.zeros((1, 6, 12)), np.zeros((1, 6, 12)), np.zeros((1, 2, 12)))
    >>> [gold.tolist() for gold in gold_tokens(result)]
    [[[5, 9]], [[6, 8]]]
    """
    following = [position + 1 for position in result.prediction_positions]
    return result.ids_original[:, following], result.ids_counterfactual[:, following]


def normalized_logit_difference(
        logits: Float[np.ndarray, "pair *patch prediction vocab"], gold_original: Int[np.ndarray, "pair prediction"],
        gold_counterfactual: Int[np.ndarray, "pair prediction"], original_logits: Float[np.ndarray, "pair seq vocab"],
        counterfactual_logits: Float[np.ndarray, "pair seq vocab"], prediction_positions: Sequence[int],
) -> Float[np.ndarray, "pair *patch prediction"]:
    """LogitDif of every patched run, per pair (the formula of the module docstring).

    Parameters
    ----------
    logits : Float[np.ndarray, "pair *patch prediction vocab"]
        Logits of the patched runs at the prediction positions.
    gold_original, gold_counterfactual : Int[np.ndarray, "pair prediction"]
        ``y_og`` and ``y_cf`` (:func:`gold_tokens`).
    original_logits, counterfactual_logits : Float[np.ndarray, "pair seq vocab"]
        Logits of the two unpatched runs.
    prediction_positions : Sequence[int]

    Returns
    -------
    Float[np.ndarray, "pair *patch prediction"]
        NaN where ``logits`` is NaN.

    Examples
    --------
    One pair, one prediction position (1), three tokens; the original's next token is 1, the counterfactual's 2.
    The unpatched original has ``d = 0 - 2 = -2``, the unpatched counterfactual ``d = 2 - 0 = 2``. A patched run
    with logits ``(0, 0, 2)`` has ``d = 2``, the counterfactual's; one with ``(0, 1, 1)`` has ``d = 0``, halfway.

    >>> y_og, y_cf = np.array([[1]]), np.array([[2]])
    >>> original, counterfactual = np.zeros((1, 2, 3)), np.zeros((1, 2, 3))
    >>> original[0, 1], counterfactual[0, 1] = (0.0, 2.0, 0.0), (0.0, 0.0, 2.0)
    >>> patched = np.array([[[[0.0, 2.0, 0.0]], [[0.0, 0.0, 2.0]], [[0.0, 1.0, 1.0]]]])  # [pair, patch, prediction, vocab]
    >>> normalized_logit_difference(patched, y_og, y_cf, original, counterfactual, (1,)).tolist()
    [[[0.0], [1.0], [0.5]]]
    """
    n_patch_axes = logits.ndim - 3
    n_pairs, n_predictions = gold_original.shape
    index_original = gold_original.reshape(n_pairs, *([1] * n_patch_axes), n_predictions, 1)
    index_counterfactual = gold_counterfactual.reshape(n_pairs, *([1] * n_patch_axes), n_predictions, 1)
    d_patched = np.take_along_axis(logits, index_counterfactual, -1)[..., 0] - np.take_along_axis(logits, index_original, -1)[..., 0]
    pairs = np.arange(n_pairs)[:, None]
    positions = np.array(prediction_positions)[None, :]
    original, counterfactual = original_logits[pairs, positions], counterfactual_logits[pairs, positions]  # [pair, prediction, vocab]
    d_original = (np.take_along_axis(original, gold_counterfactual[..., None], -1)[..., 0]
                  - np.take_along_axis(original, gold_original[..., None], -1)[..., 0])
    d_counterfactual = (np.take_along_axis(counterfactual, gold_counterfactual[..., None], -1)[..., 0]
                        - np.take_along_axis(counterfactual, gold_original[..., None], -1)[..., 0])
    shape = (n_pairs, *([1] * n_patch_axes), n_predictions)
    return (d_patched - d_original.reshape(shape)) / (d_counterfactual - d_original).reshape(shape)


def logit_dif(result: PatchResult) -> Float[np.ndarray, "pair *patch prediction"]:
    """LogitDif of every patched run of a result, per pair.

    Parameters
    ----------
    result : PatchResult

    Returns
    -------
    Float[np.ndarray, "pair *patch prediction"]
        ``[pair, site, position, prediction]`` for a ``ResidualPatchResult`` (NaN after the prediction position),
        ``[pair, layer, head_set, prediction]`` for a ``HeadPatchResult``.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> from residualpatching.patch import patch_grid
    >>> result = patch_grid(load_bridge(), pairs_for_frame("F002", "det", 32))  # doctest: +SKIP
    >>> values = logit_dif(result)  # doctest: +SKIP
    >>> values.shape  # doctest: +SKIP
    (32, 5, 12, 5)
    >>> k = result.prediction_positions.index(10)  # position 10 predicts the matrix verb (Fig 4c)  # doctest: +SKIP
    >>> [round(float(value), 2) for value in values[:, :, 10, k].mean(0)]  # patched at position 10, Embedding to Layer 3  # doctest: +SKIP
    [0.0, 0.0, 0.0, 0.83, 1.0]
    """
    gold_original, gold_counterfactual = gold_tokens(result)
    return normalized_logit_difference(result.logits, gold_original, gold_counterfactual, result.original_logits,
                                       result.counterfactual_logits, result.prediction_positions)


def sentence_correct(result: PatchResult) -> Bool[np.ndarray, " pair"]:
    """The pairs whose original and counterfactual the model both translates correctly.

    A sentence is translated correctly when, from ``<sep>`` on, the most likely next token of the unpatched
    run is the next token of the sequence at every position. This is greedy decoding reproducing the
    head-final sentence.

    Parameters
    ----------
    result : PatchResult

    Returns
    -------
    Bool[np.ndarray, " pair"]

    Examples
    --------
    >>> ids = np.array([[1, 5, 2, 5]])  # <bos> cat <sep> cat
    >>> right, wrong = np.zeros((1, 4, 6)), np.zeros((1, 4, 6))
    >>> right[0, 2, 5], wrong[0, 2, 4] = 1.0, 1.0  # at <sep>, predict token 5 (right) or token 4 (wrong)
    >>> tokens = (("<bos>", "cat", "<sep>", "cat"),)
    >>> sentence_correct(PatchResult("F", tokens, ids, ids, (2,), (1,), ("noun",), right, right, right[:, 2:3])).tolist()
    [True]
    >>> sentence_correct(PatchResult("F", tokens, ids, ids, (2,), (1,), ("noun",), right, wrong, right[:, 2:3])).tolist()
    [False]
    """
    positions = np.arange(result.tokens_original[0].index(SEP), result.ids_original.shape[1] - 1)
    original = (result.original_logits[:, positions].argmax(-1) == result.ids_original[:, positions + 1]).all(1)
    counterfactual = (result.counterfactual_logits[:, positions].argmax(-1) == result.ids_counterfactual[:, positions + 1]).all(1)
    return original & counterfactual


def mean_std_over_pairs(values: Float[np.ndarray, "pair *patch prediction"], keep: Bool[np.ndarray, " pair"] | None = None,
                        ) -> tuple[Float[np.ndarray, "*patch prediction"], Float[np.ndarray, "*patch prediction"]]:
    """Mean and standard deviation of LogitDif over pairs.

    Parameters
    ----------
    values : Float[np.ndarray, "pair *patch prediction"]
        Per-pair values, e.g. from :func:`logit_dif`.
    keep : Bool[np.ndarray, " pair"], optional
        Pairs that enter the statistics (:func:`sentence_correct`). Default: every pair, which is how the
        residual-stream grids of Fig 4 are averaged, after checking that every pair is translated correctly.

    Returns
    -------
    tuple[Float[np.ndarray, "*patch prediction"], Float[np.ndarray, "*patch prediction"]]
        The mean and the population standard deviation (``np.nanstd``, ``ddof=0``) over the pairs, NaN values
        ignored. This is the spread printed as ``±`` in Fig 4 and drawn as error bars in Fig 6. It is not a
        standard error: it is not divided by the square root of the number of pairs.

    Examples
    --------
    >>> values = np.array([[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]])
    >>> [statistic.tolist() for statistic in mean_std_over_pairs(values, np.array([True, True, False]))]
    [[2.0, 3.0], [1.0, 1.0]]
    >>> [statistic.round(2).tolist() for statistic in mean_std_over_pairs(values)]
    [[4.33, 5.0], [3.4, 2.94]]
    """
    if keep is not None:
        # The mask is laid out as [pair, prediction] and broadcast, as in the research code. The memory layout
        # that np.where returns, and with it the order of NumPy's float32 summation, depends on this; another
        # construction changes the last digit of the means.
        alive = np.repeat(keep[:, None], values.shape[-1], axis=1)
        mask = np.broadcast_to(alive.reshape(len(keep), *([1] * (values.ndim - 2)), values.shape[-1]), values.shape)
        values = np.where(mask, values, np.nan)
    with warnings.catch_warnings():  # a cell that is NaN in every pair (patched after the prediction position) stays NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=0), np.nanstd(values, axis=0)


def top_tokens(logits: Float[np.ndarray, "*run vocab"]) -> Int[np.ndarray, "*run"]:
    """The most likely token of every run.

    Parameters
    ----------
    logits : Float[np.ndarray, "*run vocab"]

    Returns
    -------
    Int[np.ndarray, "*run"]
        Token ids; 0 where the logits are NaN.

    Examples
    --------
    >>> top_tokens(np.array([[0.0, 2.0, 1.0], [np.nan, np.nan, np.nan]])).tolist()
    [1, 0]
    """
    return np.where(np.isnan(logits), -np.inf, logits).argmax(-1)


# ---------------------------------------------------------------------------------------------------------------------
# Residual stream (Sec 4.1)
# ---------------------------------------------------------------------------------------------------------------------


def iia(result: ResidualPatchResult) -> Float[np.ndarray, "site position prediction"]:
    """The fraction of pairs whose most likely token under a patch is the counterfactual's next token.

    The name stands for interchange intervention accuracy. It is the 0/1 companion of LogitDif: LogitDif says how
    far the two gold logits moved, this says whether the prediction changed to the counterfactual's token.

    Parameters
    ----------
    result : ResidualPatchResult

    Returns
    -------
    Float[np.ndarray, "site position prediction"]
        Over all pairs; NaN after the prediction position.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> from residualpatching.patch import patch_grid
    >>> result = patch_grid(load_bridge(), pairs_for_frame("F002", "det", 32))  # doctest: +SKIP
    >>> k = result.prediction_positions.index(8)  # position 8 predicts the object's determiner (Fig 4a)  # doctest: +SKIP
    >>> iia(result)[:, 8, k].tolist(), iia(result)[:, 4, k].tolist()  # patched at position 8, and at its source 4  # doctest: +SKIP
    ([0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0, 0.0])
    """
    _, gold_counterfactual = gold_tokens(result)
    hit = (top_tokens(result.logits) == gold_counterfactual[:, None, None, :]).astype(np.float32)
    hit[np.isnan(result.logits[..., 0])] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(hit, axis=0)


def others_intact(result: ResidualPatchResult) -> Float[np.ndarray, " prediction"]:
    """Per prediction position ``k``: how often the other prediction positions keep the original's token under the patches that can reach ``k``.

    A patch at another prediction position ``j``'s own position or source position is meant to change ``j``, so
    those two positions are left out for ``j``. Every remaining patch that moves ``j`` off the original's next
    token is a disturbance the patch was not aimed at.

    Parameters
    ----------
    result : ResidualPatchResult

    Returns
    -------
    Float[np.ndarray, " prediction"]
        Fractions in ``[0, 1]`` over pairs, sites, patch positions and the other prediction positions.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> from residualpatching.patch import patch_grid
    >>> others_intact(patch_grid(load_bridge(), pairs_for_frame("F002", "det", 32))).tolist()  # doctest: +SKIP
    [1.0, 1.0, 1.0, 1.0, 1.0]
    """
    gold_original, _ = gold_tokens(result)
    correct = (top_tokens(result.logits) == gold_original[:, None, None, :]).astype(np.float32)  # [pair, site, position, prediction]
    valid = ~np.isnan(result.logits[..., 0])
    n_predictions = len(result.prediction_positions)
    out = np.full(n_predictions, np.nan, dtype=np.float32)
    for k in range(n_predictions):
        kept = total = 0.0
        for j in range(n_predictions):
            if j == k:
                continue
            reachable = valid[..., k] & valid[..., j]
            reachable[:, :, [result.prediction_positions[j], result.source_positions[j]]] = False
            kept += correct[..., j][reachable].sum()
            total += reachable.sum()
        if total:
            out[k] = kept / total
    return out


def first_site(values: Float[np.ndarray, " site"], above: bool) -> int | None:
    """The first site, in row order, whose value is on the given side of :data:`THRESHOLD`.

    Parameters
    ----------
    values : Float[np.ndarray, " site"]
        One value per site; NaN entries are skipped.
    above : bool
        Look for the first value ``>= THRESHOLD`` (True) or the first value ``< THRESHOLD`` (False).

    Returns
    -------
    int or None
        Index of the site; ``None`` when no site qualifies.

    Examples
    --------
    >>> first_site(np.array([0.0, 0.2, 0.7, 1.0]), above=True), first_site(np.array([1.0, 0.9, 0.1]), above=False)
    (2, 2)
    >>> first_site(np.array([np.nan, 0.9]), above=False) is None
    True
    """
    for index, value in enumerate(values):
        if np.isnan(value):
            continue
        if (above and value >= THRESHOLD) or (not above and value < THRESHOLD):
            return index
    return None


@dataclass(frozen=True)
class ResidualPosition:
    """What the residual-stream grid says about one prediction position (one row of the summary of Sec 4.1).

    Parameters
    ----------
    prediction_position : int
    predicts : str
        Position and word of the predicted token in pair 0's original, e.g. ``"11_rescues"``.
    part_of_speech : str
        Part of speech of the predicted word.
    source_position : int
        Head-initial position of the predicted word.
    source_token : str
        The same word at its source, e.g. ``"3_rescues"``.
    migration_site : str
        Row label (``hf_patch.site_names``: ``Embedding``, ``Layer 0``, ...) of the first site at which patching the
        prediction position itself flips the prediction (:func:`iia` ``>= THRESHOLD``): by the output of that layer
        the word has arrived. ``"none"`` if no site does.
    source_release_site : str
        Label of the first site at which patching the source position no longer flips the prediction
        (:func:`iia` ``< THRESHOLD``): by the output of that layer the word has left its source. ``"never"`` if
        every site still flips it.
    stored_copy : str
        ``"no"`` when no patch at any other position flips the prediction at any site. Otherwise the strongest such
        position and site, e.g. ``"4_this at Layer 1 (IIA 0.75)"``: a third position that holds the word (a
        "backup position" in Sec 4.1).
    n_copies : int
        Number of (site, position) cells that flip the prediction away from the prediction and source positions.
    others_intact : float
        :func:`others_intact` of this prediction position.

    Examples
    --------
    >>> row = ResidualPosition(10, "11_rescues", "verb", 3, "3_rescues", "Layer 2", "Layer 2", "no", 0, 1.0)
    >>> row.migration_site, row.stored_copy
    ('Layer 2', 'no')
    """

    prediction_position: int
    predicts: str
    part_of_speech: str
    source_position: int
    source_token: str
    migration_site: str
    source_release_site: str
    stored_copy: str
    n_copies: int
    others_intact: float


def residual_positions(result: ResidualPatchResult) -> list[ResidualPosition]:
    """One summary row per prediction position of a residual-stream grid.

    These rows back three statements of Sec 4.1: each part of speech migrates at its own layer
    (``migration_site``), patching the source after that layer no longer has an effect (``source_release_site``),
    and no other position holds a copy of the source token (``stored_copy``, ``others_intact``).

    Parameters
    ----------
    result : ResidualPatchResult

    Returns
    -------
    list[ResidualPosition]
        In the order of ``result.prediction_positions``. The words shown are those of pair 0's original.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> from residualpatching.patch import patch_grid
    >>> rows = residual_positions(patch_grid(load_bridge(), pairs_for_frame("F002", "det", 32)))  # doctest: +SKIP
    >>> [(row.predicts, row.part_of_speech, row.migration_site, row.source_release_site, row.stored_copy) for row in rows[2:4]]  # doctest: +SKIP
    [('9_every', 'determiner', 'Layer 3', 'Layer 3', 'no'), ('10_vulture', 'noun', 'Layer 2', 'Layer 2', 'no')]
    """
    flips, intact = iia(result), others_intact(result)
    labels = site_names(len(result.sites) - 1)  # the sites are the embedding, then the output of each layer
    tokens = result.tokens_original[0]
    rows = []
    for k, position in enumerate(result.prediction_positions):
        source = result.source_positions[k]
        migration = first_site(flips[:, position, k], above=True)
        release = first_site(flips[:, source, k], above=False)
        copies = [(float(flips[s, q, k]), q, s) for s in range(len(result.sites)) for q in range(position + 1)
                  if q not in (position, source) and flips[s, q, k] >= THRESHOLD]
        best = max(copies) if copies else None
        rows.append(ResidualPosition(
            prediction_position=position,
            predicts=f"{position + 1}_{tokens[position + 1]}",
            part_of_speech=result.parts_of_speech[k],
            source_position=source,
            source_token=f"{source}_{tokens[source]}",
            migration_site=labels[migration] if migration is not None else "none",
            source_release_site=labels[release] if release is not None else "never",
            stored_copy=f"{best[1]}_{tokens[best[1]]} at {labels[best[2]]} (IIA {best[0]:.2f})" if best else "no",
            n_copies=len(copies),
            others_intact=float(intact[k]),
        ))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Single heads (Sec 4.2)
# ---------------------------------------------------------------------------------------------------------------------


def head_label(iia_h0: float, iia_h1: float, iia_both: float) -> str:
    """The reading of one prediction position at one layer from the flip rates of the three head sets.

    Parameters
    ----------
    iia_h0, iia_h1, iia_both : float
        Fraction of pairs whose prediction flips to the counterfactual's token when head 0, head 1, or both
        heads of the layer are patched.

    Returns
    -------
    str
        One of :data:`LABELS`. ``"h0"`` / ``"h1"``: that head alone flips the prediction (rate ``>= THRESHOLD``)
        and the other does not; ``"either"``: each alone flips it; ``"joint"``: neither alone does, both together
        do; ``"none"``: both together do not.

    Examples
    --------
    >>> head_label(1.0, 0.0, 1.0), head_label(0.1, 0.9, 1.0), head_label(0.9, 0.9, 1.0), head_label(0.2, 0.3, 1.0), head_label(0.2, 0.3, 0.1)
    ('h0', 'h1', 'either', 'joint', 'none')
    """
    if np.isnan(iia_both) or iia_both < THRESHOLD:
        return "none"
    alone_0, alone_1 = iia_h0 >= THRESHOLD, iia_h1 >= THRESHOLD
    return "either" if alone_0 and alone_1 else "h0" if alone_0 else "h1" if alone_1 else "joint"


@dataclass(frozen=True)
class HeadPosition:
    """The single-head patching of one prediction position at one layer (one point of each line of Fig 6).

    Parameters
    ----------
    prediction_position : int
    predicts : str
        Position and word of the predicted token in pair 0's original, e.g. ``"11_the"``.
    part_of_speech : str
        Part of speech of the predicted word.
    source_position : int
        Head-initial position of the predicted word.
    source_token : str
        The same word at its source, e.g. ``"1_the"``.
    n_pairs : int
        Pairs that enter the statistics: those the model translates correctly (:func:`sentence_correct`).
    logit_dif : Mapping[str, float]
        Head set -> mean LogitDif over those pairs.
    logit_dif_std : Mapping[str, float]
        Head set -> population standard deviation of LogitDif over those pairs (not a standard error).
    iia : Mapping[str, float]
        Head set -> fraction of those pairs whose prediction flips to the counterfactual's token.
    label : str
        :func:`head_label` of the three flip rates; ``"n/a"`` when no pair is kept.

    Examples
    --------
    >>> row = HeadPosition(10, "11_the", "determiner", 1, "1_the", 32, {"h0": 0.9, "h1": 0.16, "both": 1.0},
    ...                    {"h0": 0.1, "h1": 0.12, "both": 0.0}, {"h0": 1.0, "h1": 0.0, "both": 1.0}, "h0")
    >>> row.logit_dif["h0"], row.label
    (0.9, 'h0')
    """

    prediction_position: int
    predicts: str
    part_of_speech: str
    source_position: int
    source_token: str
    n_pairs: int
    logit_dif: Mapping[str, float]
    logit_dif_std: Mapping[str, float]
    iia: Mapping[str, float]
    label: str


def head_positions(result: HeadPatchResult, layer: int) -> list[HeadPosition]:
    """One row per prediction position for one layer of a single-head patching result.

    Only pairs whose two sentences the model translates correctly are used (:func:`sentence_correct`).

    Parameters
    ----------
    result : HeadPatchResult
    layer : int
        Counted from 0.

    Returns
    -------
    list[HeadPosition]
        In the order of ``result.prediction_positions``.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.heads import patch_heads
    >>> from residualpatching.model import load_bridge
    >>> result = patch_heads(load_bridge(), pairs_for_frame("F007", "det", 32))  # doctest: +SKIP
    >>> row = head_positions(result, 2)[4]  # doctest: +SKIP
    >>> row.predicts, row.part_of_speech, row.n_pairs, row.label  # doctest: +SKIP
    ('15_which', 'relativizer', 32, 'h1')
    >>> {name: round(value, 2) for name, value in row.logit_dif.items()}  # doctest: +SKIP
    {'h0': 0.0, 'h1': 1.0, 'both': 1.0}
    """
    keep = sentence_correct(result)
    _, gold_counterfactual = gold_tokens(result)
    flipped = (top_tokens(result.logits) == gold_counterfactual[:, None, None, :]).astype(np.float32)
    flip_rate, _ = mean_std_over_pairs(flipped[:, layer], keep)  # [head_set, prediction]
    mean, std = mean_std_over_pairs(logit_dif(result)[:, layer], keep)
    n_pairs = int(keep.sum())
    tokens = result.tokens_original[0]
    rows = []
    for k, position in enumerate(result.prediction_positions):
        source = result.source_positions[k]
        rates = {name: float(flip_rate[h, k]) for h, name in enumerate(result.head_sets)}
        rows.append(HeadPosition(
            prediction_position=position,
            predicts=f"{position + 1}_{tokens[position + 1]}",
            part_of_speech=result.parts_of_speech[k],
            source_position=source,
            source_token=f"{source}_{tokens[source]}",
            n_pairs=n_pairs,
            logit_dif={name: float(mean[h, k]) for h, name in enumerate(result.head_sets)},
            logit_dif_std={name: float(std[h, k]) for h, name in enumerate(result.head_sets)},
            iia=rates,
            label=head_label(rates["h0"], rates["h1"], rates["both"]) if n_pairs else "n/a",
        ))
    return rows


@dataclass(frozen=True)
class PartOfSpeechRow:
    """The prediction positions of one part of speech at one layer, pooled (one row and one layer of Table 2).

    Parameters
    ----------
    part_of_speech : str
    n_positions : int
        Prediction positions pooled.
    n_dropped : int
        Prediction positions left out because fewer than :data:`MIN_PAIRS` pairs were translated correctly.
    logit_dif : Mapping[str, float]
        Head set -> mean over the pooled positions of each position's mean LogitDif over pairs.
    logit_dif_std : Mapping[str, float]
        Head set -> population standard deviation (``ddof=0``) of the same per-position means over the positions.
        This is the ``±`` of Table 2. It is neither a standard error nor a spread over pairs.
    labels : Mapping[str, int]
        :func:`head_label` -> number of pooled positions with that label, for every label of :data:`LABELS`.

    Examples
    --------
    >>> row = PartOfSpeechRow("relativizer", 21, 0, {"h0": 0.0, "h1": 1.0, "both": 1.0}, {"h0": 0.0, "h1": 0.0, "both": 0.0},
    ...                       {"h0": 0, "h1": 21, "either": 0, "joint": 0, "none": 0})
    >>> row.n_positions, row.logit_dif["h1"]
    (21, 1.0)
    """

    part_of_speech: str
    n_positions: int
    n_dropped: int
    logit_dif: Mapping[str, float]
    logit_dif_std: Mapping[str, float]
    labels: Mapping[str, int]


def by_part_of_speech(rows: Sequence[HeadPosition]) -> dict[str, PartOfSpeechRow]:
    """Pool prediction positions by the part of speech they predict (the cells of Table 2).

    Parameters
    ----------
    rows : Sequence[HeadPosition]
        Rows of one layer, usually of several frames (:func:`head_positions`).

    Returns
    -------
    dict[str, PartOfSpeechRow]
        Part of speech -> its pooled row, in the order the parts of speech first occur in ``rows``.

    Examples
    --------
    >>> def position(h1: float) -> HeadPosition:
    ...     return HeadPosition(8, "9_cat", "noun", 2, "2_cat", 32, {"h0": 0.0, "h1": h1, "both": 1.0}, {}, {}, "h1")
    >>> pooled = by_part_of_speech([position(1.0), position(0.9)])["noun"]
    >>> pooled.n_positions, round(pooled.logit_dif["h1"], 2), round(pooled.logit_dif_std["h1"], 2), pooled.labels["h1"]
    (2, 0.95, 0.05, 2)
    """
    groups: dict[str, list[HeadPosition]] = {}
    for row in rows:
        groups.setdefault(row.part_of_speech, []).append(row)
    pooled = {}
    for part_of_speech, group in groups.items():
        kept = [row for row in group if row.n_pairs >= MIN_PAIRS]
        means, stds = {}, {}
        for name in HEAD_SETS:
            values = np.array([row.logit_dif[name] for row in kept], dtype=float)
            means[name] = float(values.mean()) if len(values) else float("nan")
            stds[name] = float(values.std()) if len(values) else float("nan")
        pooled[part_of_speech] = PartOfSpeechRow(
            part_of_speech=part_of_speech, n_positions=len(kept), n_dropped=len(group) - len(kept), logit_dif=means,
            logit_dif_std=stds, labels={label: sum(row.label == label for row in kept) for label in LABELS})
    return pooled
