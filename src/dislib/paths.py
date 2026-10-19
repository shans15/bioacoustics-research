"""Single source of truth for filesystem paths.

Nothing else in the code hardcodes a path. Every path derives from the data root,
which is read from the ``DIS_DATA_ROOT`` environment variable (default ``./data``).

On Colab the setup notebook sets ``DIS_DATA_ROOT=/content/drive/MyDrive/dis/data``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_ROOT = "./data"
ENV_VAR = "DIS_DATA_ROOT"


@dataclass(frozen=True)
class Paths:
    """Resolved project paths, all under a single data root.

    Attributes mirror the ``data/`` subfolder layout in CLAUDE.md section 4.
    """

    root: Path

    @property
    def raw(self) -> Path:
        """Transient raw audio (deleted after processing)."""
        return self.root / "raw"

    @property
    def meta(self) -> Path:
        """Collated annotation CSVs and exploration outputs."""
        return self.root / "meta"

    @property
    def interim(self) -> Path:
        """Intermediate artifacts between processing steps."""
        return self.root / "interim"

    @property
    def processed(self) -> Path:
        """Processed, persistent outputs (e.g. the frozen window table)."""
        return self.root / "processed"

    @property
    def features(self) -> Path:
        """Feature caches (waveforms/, spectrograms/)."""
        return self.root / "features"

    @property
    def waveforms(self) -> Path:
        """32 kHz mono waveform cache (used by Perch)."""
        return self.features / "waveforms"

    @property
    def spectrograms(self) -> Path:
        """Spectrogram cache (used by our models)."""
        return self.features / "spectrograms"

    @property
    def embeddings(self) -> Path:
        """Embedding files, one per encoder."""
        return self.root / "embeddings"

    @property
    def windows_parquet(self) -> Path:
        """The one frozen window table (CLAUDE.md section 6.1)."""
        return self.processed / "windows.parquet"

    def ensure(self) -> "Paths":
        """Create all data subfolders if missing; return self for chaining."""
        for p in (
            self.raw,
            self.meta,
            self.interim,
            self.processed,
            self.features,
            self.waveforms,
            self.spectrograms,
            self.embeddings,
        ):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(data_root: str | os.PathLike[str] | None = None) -> Paths:
    """Resolve project paths from an explicit root or ``DIS_DATA_ROOT``.

    Args:
        data_root: Explicit data root. If ``None``, reads the ``DIS_DATA_ROOT``
            environment variable, falling back to ``./data``.

    Returns:
        A :class:`Paths` instance rooted at the resolved, absolute data root.
    """
    if data_root is None:
        data_root = os.environ.get(ENV_VAR, DEFAULT_DATA_ROOT)
    return Paths(root=Path(data_root).expanduser().resolve())
