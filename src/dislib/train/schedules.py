"""Learning-rate schedules (warmup + cosine). Owner implements (section 9)."""

from __future__ import annotations

from typing import Any

import torch


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: dict[str, Any],
    steps_per_epoch: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build an LR scheduler (e.g. linear warmup then cosine decay) from config.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(stage4): warmup + cosine schedule")
