"""Seed everything for reproducible runs (CLAUDE.md section 2.7)."""

from __future__ import annotations

import os
import random


def seed_everything(seed: int, deterministic: bool = True) -> int:
    """Seed Python, NumPy and (if available) PyTorch RNGs.

    Args:
        seed: The seed value.
        deterministic: If True, request deterministic cuDNN behaviour where
            supported. May slow training slightly.

    Returns:
        The seed, for logging/record-keeping.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
