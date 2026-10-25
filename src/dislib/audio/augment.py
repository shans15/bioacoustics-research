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
    """Random time crop to ``n_samples`` (zero-pad at the end if shorter).

    A longer waveform is cropped at a random start offset; a shorter one keeps its
    samples at the front and is zero-padded at the end. Pitch is untouched (pure
    time selection).
    """
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) > n_samples:
        start = int(rng.integers(0, len(wav) - n_samples + 1))
        return wav[start : start + n_samples]
    out = np.zeros(n_samples, dtype=np.float32)
    out[: len(wav)] = wav
    return out


def random_gain(wav: np.ndarray, max_db: float, rng: np.random.Generator) -> np.ndarray:
    """Apply a random gain uniformly drawn from ``[-max_db, +max_db]`` dB."""
    gain_db = float(rng.uniform(-max_db, max_db))
    factor = 10.0 ** (gain_db / 20.0)
    return (np.asarray(wav, dtype=np.float32) * factor).astype(np.float32)


def random_eq(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    max_db: float = 6.0,
    n_points: int = 5,
) -> np.ndarray:
    """Apply a random, smooth EQ curve. Never shifts pitch.

    A few random per-frequency gains (dB) are interpolated into a smooth envelope
    over the rFFT bins and multiplied onto the magnitude. Because each frequency bin
    is only scaled — never moved — the dominant frequency (species cue) is preserved
    (§10 no-pitch-shift invariant).
    """
    wav = np.asarray(wav, dtype=np.float32)
    spec = np.fft.rfft(wav)
    freqs = np.fft.rfftfreq(len(wav), 1.0 / sr)

    ctrl_f = np.linspace(0.0, freqs[-1], n_points)
    ctrl_db = rng.uniform(-max_db, max_db, size=n_points)
    gain = 10.0 ** (np.interp(freqs, ctrl_f, ctrl_db) / 20.0)

    out = np.fft.irfft(spec * gain, n=len(wav))
    return out.astype(np.float32)


def _draw_noise(bank: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw an ``n``-sample noise segment from a 1-D buffer or a 2-D [N, L] bank."""
    bank = np.asarray(bank, dtype=np.float32)
    row = bank[int(rng.integers(bank.shape[0]))] if bank.ndim == 2 else bank
    if len(row) >= n:
        start = int(rng.integers(0, len(row) - n + 1))
        return row[start : start + n]
    out = np.zeros(n, dtype=np.float32)
    out[: len(row)] = row
    return out


def foreign_noise_mix(
    wav: np.ndarray,
    noise_bank: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mix in foreign (out-of-event) noise scaled to a target SNR.

    The noise segment is scaled so that ``10*log10(P_signal / P_added) == snr_db``.
    Degenerate silent signal or noise returns the signal unchanged.
    """
    wav = np.asarray(wav, dtype=np.float32)
    noise = _draw_noise(noise_bank, len(wav), rng)

    p_sig = float(np.mean(wav**2))
    p_noise = float(np.mean(noise**2))
    if p_sig <= 0.0 or p_noise <= 0.0:
        return wav.copy()

    scale = np.sqrt(p_sig / (p_noise * 10.0 ** (snr_db / 10.0)))
    return (wav + scale * noise).astype(np.float32)


def spec_augment(spec: np.ndarray, cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """SpecAugment: zero out time masks and SMALL frequency masks. Never pitch-shift.

    Frequency masks are capped small (``specaugment_freq_max`` or ~10 % of the mel
    axis) so frequency stays a usable species cue (§10). Shape is preserved.

    Args:
        spec: 2-D spectrogram [n_mels, n_frames].
        cfg: ``specaugment_time_masks`` / ``specaugment_freq_masks`` counts, with
            optional ``specaugment_time_max`` / ``specaugment_freq_max`` widths.
        rng: Random generator.

    Returns:
        A masked copy of ``spec`` (same shape and dtype).
    """
    out = np.array(spec, dtype=np.float32, copy=True)
    n_mels, n_frames = out.shape

    n_time = int(cfg.get("specaugment_time_masks", 0))
    n_freq = int(cfg.get("specaugment_freq_masks", 0))
    max_t = int(cfg.get("specaugment_time_max", max(1, round(0.10 * n_frames))))
    max_f = int(cfg.get("specaugment_freq_max", max(1, round(0.10 * n_mels))))

    for _ in range(n_time):
        w = int(rng.integers(1, max_t + 1))
        t0 = int(rng.integers(0, max(1, n_frames - w + 1)))
        out[:, t0 : t0 + w] = 0.0
    for _ in range(n_freq):
        w = int(rng.integers(1, max_f + 1))
        f0 = int(rng.integers(0, max(1, n_mels - w + 1)))
        out[f0 : f0 + w, :] = 0.0
    return out
