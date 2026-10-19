"""Generic train/val loop: checkpointing, AMP. Owner implements (section 9)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.utils.data import DataLoader


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    loss_fn: Callable[..., torch.Tensor],
    cfg: dict[str, Any],
    run_dir: Path,
) -> Path:
    """Run the training loop and return the best checkpoint path.

    Shared across supervised / SimCLR / bio-site training. Handles optimisation,
    AMP, periodic validation + monitors, and checkpointing into ``run_dir``.

    Args:
        model: The model to train.
        train_loader: Training data loader.
        val_loader: Optional validation loader.
        loss_fn: Loss callable appropriate to the objective.
        cfg: Resolved training config.
        run_dir: Output dir from :func:`dis.utils.run_dir.create_run_dir`.

    Returns:
        Path to the best checkpoint.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(stage4): generic train/val loop with AMP + checkpointing")
