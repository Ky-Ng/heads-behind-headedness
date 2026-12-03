"""What one patching run stores (one language, one prediction target), and LogitDif (Sec 3.3) computed from it."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from jaxtyping import Float, Shaped


@dataclass(frozen=True)
class PatchingResult:
    """Patched and unpatched logits of the two scored tokens for every pair of one language and one prediction target.

    Parameters
    ----------
    language : str
        Key of ``stimuli.LANGUAGES``.
    target : str
        Key of ``config.N_PREFILL``: which answer token is predicted.
    logits : Float[np.ndarray, "pair site column 2"]
        float32: logits of (original's scored token, counterfactual's scored token) at the last position when
        ``site`` is patched at ``column``. Sites are the embedding output and the output of each layer; the last
        column is the prediction position.
    base, counterfactual : Float[np.ndarray, "pair 2"]
        The same two logits in the unpatched original run and the unpatched counterfactual run.
    kinds : Shaped[np.ndarray, " column"]
        Strings from ``config.COLUMN_KINDS``.
    original_tokens, counterfactual_tokens : Shaped[np.ndarray, "pair column"]
        Token strings at the patched positions.
    original_scored, counterfactual_scored : Shaped[np.ndarray, " pair"]
        The scored token strings.
    original_english, counterfactual_english : Shaped[np.ndarray, " pair"]
        English sentences.
    original_answer, counterfactual_answer : Shaped[np.ndarray, " pair"]
        Gemma's whole greedy translations.
    original_prompt, counterfactual_prompt : Shaped[np.ndarray, " pair"]
        The full text fed to the model: the chat-formatted user turn plus the prefilled answer tokens.
    n_candidates, n_valid : int
        Sentences whose greedy translation was checked, and how many of them were valid.
    prefix_gap : float
        Largest relative difference between the two runs' streams at the positions before the first differing
        token, over pairs and sites. It is 0 when patching the instruction would change nothing.

    Examples
    --------
    >>> import tempfile
    >>> text = np.array(["x"])
    >>> result = PatchingResult(
    ...     language="japanese", target="subject_noun", logits=np.zeros((1, 3, 2, 2), np.float32),
    ...     base=np.array([[5.0, 1.0]]), counterfactual=np.array([[0.0, 6.0]]), kinds=np.array(["english", "template"]),
    ...     original_tokens=np.array([["▁dog", "\\n"]]), counterfactual_tokens=np.array([["▁fox", "\\n"]]),
    ...     original_scored=np.array(["犬"]), counterfactual_scored=np.array(["狐"]), original_english=text,
    ...     counterfactual_english=text, original_answer=text, counterfactual_answer=text, original_prompt=text,
    ...     counterfactual_prompt=text, n_candidates=4, n_valid=2, prefix_gap=0.0)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     loaded = PatchingResult.load(result.save(Path(tmp) / "patching_subject_noun.npz"))
    >>> loaded.language, loaded.n_valid, loaded.logits.shape, str(loaded.original_scored[0])
    ('japanese', 2, (1, 3, 2, 2), '犬')
    """

    language: str
    target: str
    logits: Float[np.ndarray, "pair site column 2"]
    base: Float[np.ndarray, "pair 2"]
    counterfactual: Float[np.ndarray, "pair 2"]
    kinds: Shaped[np.ndarray, " column"]
    original_tokens: Shaped[np.ndarray, "pair column"]
    counterfactual_tokens: Shaped[np.ndarray, "pair column"]
    original_scored: Shaped[np.ndarray, " pair"]
    counterfactual_scored: Shaped[np.ndarray, " pair"]
    original_english: Shaped[np.ndarray, " pair"]
    counterfactual_english: Shaped[np.ndarray, " pair"]
    original_answer: Shaped[np.ndarray, " pair"]
    counterfactual_answer: Shaped[np.ndarray, " pair"]
    original_prompt: Shaped[np.ndarray, " pair"]
    counterfactual_prompt: Shaped[np.ndarray, " pair"]
    n_candidates: int
    n_valid: int
    prefix_gap: float

    def save(self, path: Path) -> Path:
        """Write every field to a compressed ``.npz`` file.

        Parameters
        ----------
        path : Path
            Missing parent folders are created.

        Returns
        -------
        Path
            ``path``.

        Examples
        --------
        >>> result.save(folder / "patching_matrix_verb.npz").name  # doctest: +SKIP
        'patching_matrix_verb.npz'
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **asdict(self))
        return path

    @classmethod
    def load(cls, path: Path) -> PatchingResult:
        """Read a file written by :meth:`save`.

        Parameters
        ----------
        path : Path

        Returns
        -------
        PatchingResult
            The scalar fields come back as ``str``, ``int`` and ``float``.

        Examples
        --------
        >>> from experiments.exp3migrationheadsgemma.config import PATCHING
        >>> stored = PatchingResult.load(PATCHING / "japanese" / "patching_matrix_verb.npz")
        >>> stored.logits.shape, stored.n_candidates, stored.n_valid
        ((32, 35, 14, 2), 402, 318)
        """
        with np.load(path) as stored:
            fields = {name: stored[name] for name in stored.files}
        scalars = {"language": str, "target": str, "n_candidates": int, "n_valid": int, "prefix_gap": float}
        return cls(**{name: scalars[name](value) if name in scalars else value for name, value in fields.items()})


def logit_dif(logits: Float[np.ndarray, "pair *patch 2"], base: Float[np.ndarray, "pair 2"],
              counterfactual: Float[np.ndarray, "pair 2"]) -> Float[np.ndarray, "pair *patch"]:
    """LogitDif per pair: 0 when the patched run behaves like the original, 1 when like the counterfactual.

    With ``d = logit(counterfactual's token) - logit(original's token)`` at the prediction position,
    ``LogitDif = (d_patched - d_original) / (d_counterfactual - d_original)``. This is the normalisation of the toy
    experiment (Sec 3.3) on the two scored tokens.

    Parameters
    ----------
    logits : Float[np.ndarray, "pair *patch 2"]
        (original's token, counterfactual's token) logits of the patched runs.
    base, counterfactual : Float[np.ndarray, "pair 2"]
        The same two logits in the unpatched original and counterfactual runs.

    Returns
    -------
    Float[np.ndarray, "pair *patch"]

    Examples
    --------
    >>> base, cf = np.array([[5.0, 1.0]]), np.array([[0.0, 6.0]])
    >>> logit_dif(np.array([[[5.0, 1.0], [0.0, 6.0], [2.0, 3.0]]]), base, cf).tolist()
    [[0.0, 1.0, 0.5]]
    """
    middle = (1,) * (logits.ndim - 2)
    diff = logits[..., 1] - logits[..., 0]
    low = (base[:, 1] - base[:, 0]).reshape(-1, *middle)
    high = (counterfactual[:, 1] - counterfactual[:, 0]).reshape(-1, *middle)
    return (diff - low) / (high - low)
