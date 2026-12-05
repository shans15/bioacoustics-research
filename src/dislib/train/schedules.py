"""Learning-rate schedules (warmup + cosine)."""

from __future__ import annotations

from typing import Any

import torch


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: dict[str, Any],
    steps_per_epoch: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build a linear-warmup then cosine-decay step-level LR scheduler.

    Args:
        optimizer: The optimizer to schedule.
        cfg: Training config; uses ``epochs``, ``warmup_epochs``, ``scheduler``.
        steps_per_epoch: Number of optimiser steps per epoch (len(train_loader)).

    Returns:
        A :class:`torch.optim.lr_scheduler.LRScheduler` stepped once per
        optimiser step (not once per epoch).
    """
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = int(cfg.get("warmup_epochs", 0)) * steps_per_epoch

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps - warmup_steps, 1),
        eta_min=0.0,
    )

    if warmup_steps == 0:
        return cosine

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1e-8,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )
