"""Channel / spectrogram augmentations. Owner implements (section 9).

Augmentations model "how it was recorded": time crop, gain, random EQ, foreign-noise
mix, SpecAugment (time masks; small freq masks).

HARD CONSTRAINT (section 10): augmentations must NEVER pitch-shift — frequency is a
species cue. Keep this invariant; ``test_augment.py`` checks pitch is unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def time_crop(wav: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Random time crop to ``n_samples`` (pad if shorter).

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(stage5): time crop")


def random_gain(wav: np.ndarray, max_db: float, rng: np.random.Generator) -> np.ndarray:
    """Apply a random gain in [-max_db, +max_db].

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(stage5): random gain")


def random_eq(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Apply a random EQ curve (no pitch shift).

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(stage5): random EQ")


def foreign_noise_mix(
    wav: np.ndarray,
    noise_bank: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mix in foreign (out-of-event) noise at a target SNR.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(stage5): foreign-noise mix")


def spec_augment(spec: np.ndarray, cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """SpecAugment: time masks and SMALL frequency masks. Never pitch-shift.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(stage5): SpecAugment (time masks; small freq masks)")
