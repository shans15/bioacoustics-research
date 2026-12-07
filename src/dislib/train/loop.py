"""Generic train/val loop: checkpointing, AMP."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import logging

import torch
from torch import nn
from torch.utils.data import DataLoader

from dislib.train.schedules import build_scheduler

log = logging.getLogger(__name__)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    cfg: dict[str, Any],
    run_dir: Path,
) -> Path:
    """Run the training loop and return the best checkpoint path.

    Shared across supervised / SimCLR / bio-site training.  ``loss_fn`` is
    called as ``loss_fn(model, batch)`` so each training objective can handle
    its own forward pass and positive-pair construction.

    AMP is activated only on CUDA (MPS/CPU train in full precision).

    Args:
        model: The model to train (moved to device in-place).
        train_loader: Training data loader.
        val_loader: Optional validation loader; used to select the best checkpoint.
        loss_fn: Called as ``loss = loss_fn(model, batch)`` each step.
        cfg: Resolved training config (see ``configs/train/*.yaml``).
        run_dir: Output dir; checkpoints written here.

    Returns:
        Path to the best checkpoint (by val loss) or the final checkpoint if
        no validation loader is provided.
    """
    device = _pick_device()
    model = model.to(device)

    optimizer = _build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))

    use_amp = cfg.get("amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_val_loss = math.inf
    best_ckpt = run_dir / "best.pt"
    last_ckpt = run_dir / "last.pt"

    for epoch in range(cfg["epochs"]):
        model.train()
        for batch in train_loader:
            batch = _to_device(batch, device)
            optimizer.zero_grad()
            with torch.amp.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model, batch)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        if device.type == "mps":
            torch.mps.empty_cache()

        if val_loader is not None and (epoch + 1) % cfg.get("val_every", 1) == 0:
            val_loss = _eval_loss(model, val_loader, loss_fn, device, use_amp)
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                _save(model, optimizer, epoch, val_loss, best_ckpt)
            log.info(
                "epoch %3d / %d | val_loss %.4f%s",
                epoch + 1, cfg["epochs"], val_loss,
                "  ← best" if is_best else "",
            )

    _save(model, optimizer, cfg["epochs"] - 1, math.nan, last_ckpt)
    return best_ckpt if best_ckpt.exists() else last_ckpt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    name = cfg.get("optimizer", "adamw").lower()
    lr = cfg["lr"]
    wd = cfg.get("weight_decay", 0.0)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {name!r}")


def _to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, (list, tuple)):
        converted = [_to_device(b, device) for b in batch]
        return type(batch)(converted)
    return batch


def _eval_loss(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            with torch.amp.autocast(device.type, enabled=use_amp):
                total += loss_fn(model, batch).item()
    return total / len(loader)


def _save(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    path: Path,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
        },
        path,
    )
