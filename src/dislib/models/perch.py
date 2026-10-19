"""Perch 2.0 wrapper: waveform batch -> Perch embeddings.

DOCUMENTED STUB (CLAUDE.md sections 5 and 9). Do NOT guess the loading code. Follow
the CURRENT Perch / perch-hoplite README to install and load the model, then fill in
:meth:`PerchEmbedder.embed`.

Contract this wrapper must satisfy:
    * Input: a batch of 5 s waveforms at 32 kHz (Perch computes its own spectrogram —
      see CLAUDE.md section 10). Do NOT feed it our spectrograms.
    * Output: float32 embeddings [N, D] aligned row-for-row with the input batch, to
      be written via ``dis.eval.embeddings`` and checked against the window table.

Install: ``pip install -e ".[perch]"`` after pinning the Perch deps in
``pyproject.toml`` per the README. References in CLAUDE.md section 12.
"""

from __future__ import annotations

import numpy as np


class PerchEmbedder:
    """Thin wrapper around a loaded Perch 2.0 model.

    Args:
        checkpoint: Identifier/path for the Perch checkpoint, per the Perch README.
        device: Compute device string (e.g. ``"cuda"`` / ``"cpu"``).
    """

    def __init__(self, checkpoint: str, device: str = "cpu") -> None:
        # Load per the current Perch / perch-hoplite README — do NOT guess.
        raise NotImplementedError(
            "TODO(stage3): load Perch 2.0 following the current perch / perch-hoplite README"
        )

    def embed(self, waveforms: np.ndarray) -> np.ndarray:
        """Embed a batch of 32 kHz, 5 s waveforms.

        Args:
            waveforms: float32 array [N, 160000] (5 s @ 32 kHz).

        Returns:
            float32 embeddings [N, D].

        Raises:
            NotImplementedError: Always — owner implements in stage 3.
        """
        raise NotImplementedError("TODO(stage3): Perch forward pass -> embeddings")
