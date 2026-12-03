"""The donor bank: the Anchor Token Head's output on donor sentences of every frame (Sec 5, the two replacement experiments).

Both replacement experiments write a mean of the head's output into recipient sentences. The means are taken
over the **donor bank**: for each of the 110 frames, sentences ``64 .. 95`` of the ``bare`` skeleton
(``config.N_DONORS`` = 32) that the model translates correctly, and for each of their head-initial word
positions the output ``z`` of layer 1 head 0 at that position (``blocks.1.attn.hook_z``, 128 numbers) together
with the frame and the anchor class of the word. ``<bos>``, ``<sep>`` and the head-final positions are not in
the bank.

- :func:`mean_output` is the one vector of the first experiment: the mean over every row of the bank.
- :func:`class_means` are the six vectors of the second: per anchor class, the mean over the rows of that class
  that come from other frames than the recipient's.

The paper's bank has 38,464 rows from 3,520 sentences (all donors are translated correctly) and takes 20 MB;
``run_donor_bank.py`` writes it to ``artifacts/donor_bank.npz``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Float, Int

from experiments.exp2anchortokenhead.config import ANCHOR_CLASSES, HEAD, LAYER, N_DONORS, N_RECIPIENTS, REPLACEMENT_SKELETON
from experiments.exp2anchortokenhead.stimuli import INTERVENTION_FRAMES, Sentences, sample
from residualpatching.headoutput import read_head, teacher_forced_correct

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


@dataclass(frozen=True)
class DonorBank:
    """One row per head-initial word position of every donor sentence.

    Parameters
    ----------
    frame : Int[np.ndarray, " row"]
        Index of the row's frame in ``stimuli.INTERVENTION_FRAMES``.
    anchor_class : Int[np.ndarray, " row"]
        Index of the word's anchor class in ``config.ANCHOR_CLASSES``.
    output : Float[np.ndarray, "row d_head"]
        The head's output at that position, float32.
    frame_ids : tuple[str, ...]
        The frames the bank covers, in the order they were run.
    n_donors : tuple[int, ...]
        Per covered frame, the donor sentences kept (translated correctly), of ``config.N_DONORS``.

    Examples
    --------
    >>> bank = DonorBank(np.array([0, 0, 1]), np.array([0, 1, 0]), np.ones((3, 2), dtype=np.float32), ("F001", "F002"), (1, 1))
    >>> len(bank)
    3
    """

    frame: Int[np.ndarray, " row"]
    anchor_class: Int[np.ndarray, " row"]
    output: Float[np.ndarray, "row d_head"]
    frame_ids: tuple[str, ...]
    n_donors: tuple[int, ...]

    def __len__(self) -> int:
        """Number of rows.

        Returns
        -------
        int

        Examples
        --------
        >>> len(DonorBank(np.zeros(2, int), np.zeros(2, int), np.zeros((2, 4), np.float32), ("F001",), (1,)))
        2
        """
        return len(self.output)

    def save(self, path: Path) -> Path:
        """Write the bank as an uncompressed ``.npz`` of plain arrays.

        Parameters
        ----------
        path : Path

        Returns
        -------
        Path
            ``path``.

        Examples
        --------
        >>> import tempfile
        >>> bank = DonorBank(np.array([0, 0]), np.array([0, 1]), np.ones((2, 4), np.float32), ("F001",), (1,))
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     restored = DonorBank.load(bank.save(Path(tmp) / "bank.npz"))
        >>> restored.frame_ids, restored.n_donors, bool((restored.output == bank.output).all())
        (('F001',), (1,), True)
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, frame=self.frame, anchor_class=self.anchor_class, output=self.output,
                 frame_ids=np.array(self.frame_ids), n_donors=np.array(self.n_donors, dtype=np.int64))
        return path

    @classmethod
    def load(cls, path: Path) -> DonorBank:
        """Read a bank written by :meth:`save`.

        Parameters
        ----------
        path : Path

        Returns
        -------
        DonorBank

        Raises
        ------
        FileNotFoundError
            When the file does not exist; the message names the command that writes it.

        Examples
        --------
        >>> DonorBank.load(Path("no_such_folder") / "donor_bank.npz")
        Traceback (most recent call last):
            ...
        FileNotFoundError: no donor bank at no_such_folder/donor_bank.npz; run experiments/exp2anchortokenhead/run_donor_bank.py first
        """
        if not path.is_file():
            raise FileNotFoundError(f"no donor bank at {path}; run experiments/exp2anchortokenhead/run_donor_bank.py first")
        with np.load(path) as stored:
            return cls(stored["frame"], stored["anchor_class"], stored["output"],
                       tuple(str(f) for f in stored["frame_ids"]), tuple(int(n) for n in stored["n_donors"]))


def anchor_class_index(sentences: Sentences) -> Int[np.ndarray, " word"]:
    """The anchor class of every head-initial word of a layout, as an index into ``config.ANCHOR_CLASSES``.

    Parameters
    ----------
    sentences : Sentences

    Returns
    -------
    Int[np.ndarray, " word"]
        Aligned with ``sentences.head_initial``.

    Examples
    --------
    ``N which V N who V N V`` (F031): ``<bos>``, three words of the outer relative clause, three of the inner, the matrix verb.

    >>> anchor_class_index(sample("F031", 1)).tolist()
    [0, 2, 2, 2, 3, 3, 3, 1]
    """
    return np.array([ANCHOR_CLASSES.index(sentences.annotation[p].anchor_class) for p in sentences.head_initial], dtype=np.int64)


def donors(bridge: TransformerBridge, frame_id: str) -> Sentences:
    """The donor sentences of a frame: sentences 64 to 95 of the ``bare`` skeleton that the model translates correctly.

    Parameters
    ----------
    bridge : TransformerBridge
    frame_id : str

    Returns
    -------
    Sentences
        Correctness is tested with one forward pass (``headoutput.teacher_forced_correct``).

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> len(donors(load_bridge(), "F031"))  # doctest: +SKIP
    32
    """
    drawn = sample(frame_id, N_RECIPIENTS + N_DONORS, REPLACEMENT_SKELETON)
    later = drawn.keep(np.arange(len(drawn)) >= N_RECIPIENTS)
    return later.keep(teacher_forced_correct(bridge(later.ids), later.ids))


@torch.no_grad()
def build_bank(bridge: TransformerBridge, frame_ids: Sequence[str] | None = None) -> DonorBank:
    """Run the donor sentences of every frame and collect the head's output at their head-initial positions.

    Parameters
    ----------
    bridge : TransformerBridge
        From ``residualpatching.model.load_bridge``.
    frame_ids : Sequence[str], optional
        Default: all 110 frames of ``stimuli.INTERVENTION_FRAMES``, which is what ``run_donor_bank.py`` builds. A bank
        over fewer frames is for the tests and the examples.

    Returns
    -------
    DonorBank
        Rows ordered by frame, then donor sentence, then position.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> bank = build_bank(load_bridge(), ["F002", "F031"])  # doctest: +SKIP
    >>> len(bank), bank.output.shape, bank.n_donors  # 32 sentences of 3 words, 32 of 8  # doctest: +SKIP
    (352, (352, 128), (32, 32))
    """
    index = {f.frame_id: i for i, f in enumerate(INTERVENTION_FRAMES)}
    frame_ids = list(index) if frame_ids is None else list(frame_ids)
    frames, classes, outputs, kept = [], [], [], []
    for frame_id in frame_ids:
        sentences = donors(bridge, frame_id)
        kept.append(len(sentences))
        if not len(sentences):
            continue
        words = list(sentences.head_initial)
        output = read_head(bridge, sentences.ids, LAYER, HEAD).output[:, words]  # [sentence, word, d_head]
        outputs.append(output.reshape(-1, output.shape[-1]).numpy().astype(np.float32))
        classes.append(np.tile(anchor_class_index(sentences), len(sentences)))
        frames.append(np.full(len(sentences) * len(words), index[frame_id], dtype=np.int64))
    return DonorBank(np.concatenate(frames), np.concatenate(classes), np.concatenate(outputs), tuple(frame_ids), tuple(kept))


def mean_output(bank: DonorBank) -> Float[np.ndarray, " d_head"]:
    """The mean of the head's output over every row of the bank: the one vector of the first experiment.

    The mean is over all head-initial word positions of all donor sentences of all frames, the recipient's
    own frame included.

    Parameters
    ----------
    bank : DonorBank

    Returns
    -------
    Float[np.ndarray, " d_head"]

    Examples
    --------
    >>> bank = DonorBank(np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([[1., 0.], [3., 0.], [5., 3.]], np.float32), ("F001", "F002"), (1, 1))
    >>> mean_output(bank).tolist()
    [3.0, 1.0]
    """
    return bank.output.mean(0)


def class_means(bank: DonorBank, exclude_frame: int) -> Float[np.ndarray, "anchor_class d_head"]:
    """Per anchor class, the mean of the head's output over the rows of the other frames: the six vectors of the second experiment.

    Parameters
    ----------
    bank : DonorBank
    exclude_frame : int
        Index in ``stimuli.INTERVENTION_FRAMES`` of the recipient's frame, whose rows are left out.

    Returns
    -------
    Float[np.ndarray, "anchor_class d_head"]
        One row per class of ``config.ANCHOR_CLASSES``; NaN for a class without a row in the other frames
        (none with the paper's bank).

    Examples
    --------
    >>> bank = DonorBank(np.array([0, 0, 1, 2]), np.array([0, 1, 0, 0]), np.array([[1., 0.], [3., 0.], [5., 2.], [7., 4.]], np.float32),
    ...                  ("F001", "F002", "F003"), (1, 1, 1))
    >>> class_means(bank, exclude_frame=0)[:2].tolist()   # <bos> from frames 1 and 2; no matrix verb outside frame 0
    [[6.0, 3.0], [nan, nan]]
    """
    means = np.full((len(ANCHOR_CLASSES), bank.output.shape[1]), np.nan, dtype=np.float32)
    others = bank.frame != exclude_frame
    for code in range(len(ANCHOR_CLASSES)):
        rows = others & (bank.anchor_class == code)
        if rows.any():
            means[code] = bank.output[rows].mean(0)
    return means
