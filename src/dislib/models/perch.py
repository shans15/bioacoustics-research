"""Perch 2.0 wrapper: waveform batch -> embeddings [N, 1280].

Authentication: set KAGGLE_API_TOKEN before importing kagglehub, e.g.:
    import os; from pathlib import Path
    os.environ["KAGGLE_API_TOKEN"] = Path("~/.kaggle/access_token").expanduser().read_text().strip()
    import kagglehub

The model is downloaded once to the kagglehub cache (~/.cache/kagglehub) and
reused on subsequent runs.

Input contract:  float32 [N, 160000]  (5 s @ 32 kHz, Perch computes its own mel)
Output contract: float32 [N, 1280]
"""

from __future__ import annotations

import os

import numpy as np


# Kaggle model handle for Perch 2.0 (TF SavedModel variant).
PERCH_V2_HANDLE = "google/bird-vocalization-classifier/tensorFlow2/perch_v2/1"

# Perch normalises audio to this peak before inference.
_TARGET_PEAK = 0.25

# Perch native sample rate and window length.
SAMPLE_RATE = 32_000
WINDOW_SAMPLES = 160_000  # 5 s


class PerchEmbedder:
    """Thin wrapper around the Perch 2.0 TF SavedModel.

    Args:
        model_handle: Kaggle model handle or local path to a SavedModel dir.
            Defaults to the official Perch 2.0 Kaggle handle.
        batch_size: Maximum waveforms per TF call. 64 fits comfortably on a T4;
            use 128–256 on an A100.
    """

    def __init__(
        self,
        model_handle: str = PERCH_V2_HANDLE,
        batch_size: int = 64,
    ) -> None:
        import tensorflow as tf  # noqa: PLC0415 — optional dep, import late

        # Allow pre-mounted model path (e.g. Kaggle kernel model_sources)
        # to bypass kagglehub download entirely.
        env_path = os.environ.get("PERCH_MODEL_PATH")
        if env_path:
            model_path = env_path
        else:
            try:
                import kagglehub  # noqa: PLC0415
                model_path = kagglehub.model_download(model_handle)
            except Exception as exc:
                raise RuntimeError(
                    f"kagglehub download failed for {model_handle!r}. "
                    "Ensure KAGGLE_API_TOKEN is set before importing kagglehub."
                ) from exc

        # Prevent TF from pre-allocating all VRAM; grow on demand instead.
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)

        self._model = tf.saved_model.load(model_path)
        self._infer = self._model.signatures["serving_default"]
        self._batch_size = batch_size

        # Warm up — compiles the TF graph once so the first real batch is fast.
        dummy = np.zeros((1, WINDOW_SAMPLES), dtype=np.float32)
        self._run_batch(dummy)

    # ------------------------------------------------------------------
    def _normalize(self, wav: np.ndarray) -> np.ndarray:
        """Scale to target peak, matching Perch's internal pre-processing."""
        peak = np.max(np.abs(wav), axis=-1, keepdims=True)
        return np.where(peak > 0, wav / (peak + 1e-8) * _TARGET_PEAK, wav)

    def _run_batch(self, wav_batch: np.ndarray) -> np.ndarray:
        """Run one TF call and return float32 embeddings [B, 1280]."""
        import tensorflow as tf  # noqa: PLC0415

        wav_norm = self._normalize(wav_batch).astype(np.float32)
        outputs = self._infer(inputs=tf.constant(wav_norm))
        emb = outputs["embedding"].numpy()          # [B, 1, 1280] or [B, 1280]
        if emb.ndim == 3:
            emb = emb[:, 0, :]                      # take the single 5-s frame
        return emb.astype(np.float32)

    # ------------------------------------------------------------------
    def embed(self, waveforms: np.ndarray) -> np.ndarray:
        """Embed a batch of 32 kHz, 5 s waveforms.

        Args:
            waveforms: float32 array [N, 160000] (5 s @ 32 kHz).

        Returns:
            float32 embeddings [N, 1280].
        """
        waveforms = np.asarray(waveforms, dtype=np.float32)
        if waveforms.ndim == 1:
            waveforms = waveforms[np.newaxis]
        if waveforms.shape[-1] != WINDOW_SAMPLES:
            raise ValueError(
                f"Expected {WINDOW_SAMPLES} samples (5 s @ 32 kHz), "
                f"got {waveforms.shape[-1]}"
            )

        results = []
        for start in range(0, len(waveforms), self._batch_size):
            results.append(self._run_batch(waveforms[start : start + self._batch_size]))
        return np.concatenate(results, axis=0)
