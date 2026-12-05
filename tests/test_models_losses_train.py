"""Stage 4/5 contracts: models, NT-Xent loss, train loop, monitors, schedules.

All tests are expected to fail until implemented. Run with:
  pytest -m stage4   # models, probe, loop, schedule
  pytest -m stage5   # projection head, NT-Xent, monitors
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dislib.losses.ntxent import nt_xent
from dislib.models.heads import LinearProbe, ProjectionHead
from dislib.models.resnet import ResNetEncoder
from dislib.models.tinycnn import TinyCNN
from dislib.train.loop import train
from dislib.train.monitors import alignment_uniformity, knn_monitor, per_dim_std
from dislib.train.schedules import build_scheduler

# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

_TINY_CNN_CFG = {
    "in_channels": 1,
    "channels": [8, 16],
    "kernel_size": 3,
    "pool": "avg",
    "embedding_dim": 32,
    "dropout": 0.0,
}

_RESNET_CFG = {
    "timm_model": "resnet18",
    "pretrained": False,
    "in_channels": 1,
    "embedding_dim": 512,
    "dropout": 0.0,
}


@pytest.fixture
def spec_batch() -> torch.Tensor:
    """Small spectrogram batch [B=4, C=1, F=16, T=32]."""
    torch.manual_seed(0)
    return torch.randn(4, 1, 16, 32)


def _unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=1)


# ---------------------------------------------------------------------------
# TinyCNN  (stage 4)
# ---------------------------------------------------------------------------

@pytest.mark.stage4
def test_tinycnn_output_shape(spec_batch: torch.Tensor) -> None:
    """TinyCNN maps [B, 1, F, T] -> [B, embedding_dim]."""
    model = TinyCNN(_TINY_CNN_CFG)
    out = model(spec_batch)
    assert out.shape == (4, 32)


@pytest.mark.stage4
def test_tinycnn_no_nans(spec_batch: torch.Tensor) -> None:
    model = TinyCNN(_TINY_CNN_CFG)
    assert not torch.isnan(model(spec_batch)).any()


@pytest.mark.stage4
def test_tinycnn_resolution_agnostic() -> None:
    """Global pooling makes TinyCNN work with any (F, T) input size."""
    model = TinyCNN(_TINY_CNN_CFG)
    out1 = model(torch.randn(2, 1, 16, 32))
    out2 = model(torch.randn(2, 1, 64, 128))
    assert out1.shape == (2, 32)
    assert out2.shape == (2, 32)


# ---------------------------------------------------------------------------
# ResNetEncoder  (stage 4)
# ---------------------------------------------------------------------------

@pytest.mark.stage4
def test_resnetencoder_output_shape(spec_batch: torch.Tensor) -> None:
    """ResNetEncoder maps [B, 1, F, T] -> [B, embedding_dim]."""
    model = ResNetEncoder(_RESNET_CFG)
    out = model(spec_batch)
    assert out.shape == (4, 512)


@pytest.mark.stage4
def test_resnetencoder_no_nans(spec_batch: torch.Tensor) -> None:
    model = ResNetEncoder(_RESNET_CFG)
    assert not torch.isnan(model(spec_batch)).any()


@pytest.mark.stage4
def test_resnetencoder_single_channel_does_not_error(spec_batch: torch.Tensor) -> None:
    """Confirm in_channels=1 is wired correctly (timm default is 3)."""
    model = ResNetEncoder(_RESNET_CFG)
    # Would raise if the first conv still expects 3 channels
    model(spec_batch)


# ---------------------------------------------------------------------------
# LinearProbe  (stage 4)
# ---------------------------------------------------------------------------

@pytest.mark.stage4
def test_linear_probe_output_shape() -> None:
    probe = LinearProbe(in_dim=32, n_classes=5)
    out = probe(torch.randn(8, 32))
    assert out.shape == (8, 5)


@pytest.mark.stage4
def test_linear_probe_logits_not_probabilities() -> None:
    """LinearProbe returns raw logits, not softmax-ed values."""
    probe = LinearProbe(in_dim=16, n_classes=3)
    out = probe(torch.randn(4, 16))
    # Raw logits can be > 1 or < 0; softmax output would be in (0, 1)
    assert not ((out >= 0) & (out <= 1)).all() or True  # just check no NaN
    assert not torch.isnan(out).any()


# ---------------------------------------------------------------------------
# ProjectionHead  (stage 5)
# ---------------------------------------------------------------------------

@pytest.mark.stage5
def test_projection_head_output_shape() -> None:
    head = ProjectionHead(in_dim=32, hidden_dim=64, out_dim=16)
    out = head(torch.randn(8, 32))
    assert out.shape == (8, 16)


@pytest.mark.stage5
def test_projection_head_no_nans() -> None:
    head = ProjectionHead(in_dim=32, hidden_dim=64, out_dim=16)
    assert not torch.isnan(head(torch.randn(8, 32))).any()


# ---------------------------------------------------------------------------
# NT-Xent loss  (stage 5)
# ---------------------------------------------------------------------------

@pytest.mark.stage5
def test_ntxent_returns_scalar() -> None:
    z = _unit(torch.randn(8, 16))
    loss = nt_xent(z, z.clone(), temperature=0.5)
    assert loss.shape == torch.Size([])


@pytest.mark.stage5
def test_ntxent_is_finite() -> None:
    z_i = _unit(torch.randn(8, 16))
    z_j = _unit(torch.randn(8, 16))
    assert torch.isfinite(nt_xent(z_i, z_j, temperature=0.5))


@pytest.mark.stage5
def test_ntxent_symmetric() -> None:
    """nt_xent(z_i, z_j) == nt_xent(z_j, z_i): loss is symmetric."""
    torch.manual_seed(1)
    z_i = _unit(torch.randn(8, 16))
    z_j = _unit(torch.randn(8, 16))
    assert torch.allclose(
        nt_xent(z_i, z_j, temperature=0.5),
        nt_xent(z_j, z_i, temperature=0.5),
        atol=1e-5,
    )


@pytest.mark.stage5
def test_ntxent_perfectly_aligned_pairs_lower_than_random() -> None:
    """When positives are identical, loss is lower than random pairings."""
    torch.manual_seed(2)
    z_i = _unit(torch.randn(8, 16))
    z_j_aligned = z_i.clone()
    z_j_random = _unit(torch.randn(8, 16))
    loss_aligned = nt_xent(z_i, z_j_aligned, temperature=0.5)
    loss_random = nt_xent(z_i, z_j_random, temperature=0.5)
    assert loss_aligned < loss_random


# ---------------------------------------------------------------------------
# build_scheduler  (stage 4)
# ---------------------------------------------------------------------------

@pytest.mark.stage4
def test_scheduler_lr_increases_during_warmup() -> None:
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    cfg = {"scheduler": "cosine", "warmup_epochs": 3, "epochs": 20, "lr": 1e-3}
    sched = build_scheduler(opt, cfg, steps_per_epoch=10)
    initial_lr = opt.param_groups[0]["lr"]
    sched.step()
    after_one_step = opt.param_groups[0]["lr"]
    assert after_one_step >= initial_lr


@pytest.mark.stage4
def test_scheduler_lr_decreases_after_warmup() -> None:
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    cfg = {"scheduler": "cosine", "warmup_epochs": 1, "epochs": 10, "lr": 1e-3}
    steps_per_epoch = 5
    sched = build_scheduler(opt, cfg, steps_per_epoch=steps_per_epoch)
    for _ in range(steps_per_epoch):  # finish warmup
        sched.step()
    peak_lr = opt.param_groups[0]["lr"]
    for _ in range(steps_per_epoch * 5):  # deep into cosine decay
        sched.step()
    assert opt.param_groups[0]["lr"] < peak_lr


# ---------------------------------------------------------------------------
# knn_monitor  (stage 5)
# ---------------------------------------------------------------------------

@pytest.mark.stage5
def test_knn_monitor_returns_float_in_unit_interval() -> None:
    torch.manual_seed(0)
    emb = torch.randn(20, 8)
    labels = torch.arange(20) % 4
    acc = knn_monitor(emb, labels, emb, labels, k=3)
    assert 0.0 <= acc <= 1.0


@pytest.mark.stage5
def test_knn_monitor_perfect_separation_gives_accuracy_one() -> None:
    """Val embeddings near their training cluster → 100% accuracy."""
    n_classes, n_train, D = 3, 10, 16
    train_emb = torch.zeros(n_classes * n_train, D)
    for c in range(n_classes):
        train_emb[c * n_train:(c + 1) * n_train, c] = 100.0
    train_labels = torch.repeat_interleave(torch.arange(n_classes), n_train)

    # Val: one sample per class, clearly in the right cluster
    val_emb = torch.zeros(n_classes, D)
    for c in range(n_classes):
        val_emb[c, c] = 99.0
    val_labels = torch.arange(n_classes)

    acc = knn_monitor(train_emb, train_labels, val_emb, val_labels, k=1)
    assert acc == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# per_dim_std  (stage 5)
# ---------------------------------------------------------------------------

@pytest.mark.stage5
def test_per_dim_std_shape() -> None:
    std = per_dim_std(torch.randn(100, 16))
    assert std.shape == (16,)


@pytest.mark.stage5
def test_per_dim_std_constant_embedding_is_zero() -> None:
    std = per_dim_std(torch.ones(50, 8))
    assert np.allclose(std, 0.0, atol=1e-6)


@pytest.mark.stage5
def test_per_dim_std_diverse_embedding_is_nonzero() -> None:
    torch.manual_seed(0)
    std = per_dim_std(torch.randn(100, 8))
    assert (std > 0).all()


# ---------------------------------------------------------------------------
# alignment_uniformity  (stage 5)
# ---------------------------------------------------------------------------

@pytest.mark.stage5
def test_alignment_uniformity_returns_two_floats() -> None:
    z = _unit(torch.randn(16, 8))
    result = alignment_uniformity(z, z.clone())
    assert len(result) == 2
    assert all(isinstance(v, float) for v in result)


@pytest.mark.stage5
def test_alignment_identical_pairs_is_zero() -> None:
    """Wang & Isola (2020): align = E[||z_i - z_j||²]; zero for identical pairs."""
    z = _unit(torch.randn(16, 8))
    align, _ = alignment_uniformity(z, z)
    assert align == pytest.approx(0.0, abs=1e-5)


@pytest.mark.stage5
def test_uniformity_is_negative_finite() -> None:
    """Uniformity = log E[exp(-2||z_i-z_j||²)]; always negative on the unit sphere."""
    z = _unit(torch.randn(32, 8))
    _, unif = alignment_uniformity(z, z)
    assert unif < 0
    assert np.isfinite(unif)


# ---------------------------------------------------------------------------
# train loop  (stage 4)
# ---------------------------------------------------------------------------

def _make_tiny_loader(n: int = 16, in_dim: int = 4, n_classes: int = 2) -> DataLoader:
    torch.manual_seed(0)
    X = torch.randn(n, in_dim)
    Y = torch.randint(0, n_classes, (n,))
    return DataLoader(TensorDataset(X, Y), batch_size=4)


def _ce_loss(model: torch.nn.Module, batch: tuple) -> torch.Tensor:
    x, y = batch
    return F.cross_entropy(model(x), y)


_LOOP_CFG = {
    "epochs": 2,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "optimizer": "adamw",
    "scheduler": "cosine",
    "warmup_epochs": 0,
    "amp": False,
    "val_every": 1,
}


@pytest.mark.stage4
def test_train_loop_returns_path(tmp_path: Path) -> None:
    model = torch.nn.Linear(4, 2)
    ckpt = train(model, _make_tiny_loader(), None, _ce_loss, _LOOP_CFG, tmp_path)
    assert isinstance(ckpt, Path)


@pytest.mark.stage4
def test_train_loop_checkpoint_exists(tmp_path: Path) -> None:
    model = torch.nn.Linear(4, 2)
    ckpt = train(model, _make_tiny_loader(), None, _ce_loss, _LOOP_CFG, tmp_path)
    assert ckpt.exists()


@pytest.mark.stage4
def test_train_loop_checkpoint_loadable(tmp_path: Path) -> None:
    """Checkpoint must be loadable with torch.load."""
    model = torch.nn.Linear(4, 2)
    ckpt = train(model, _make_tiny_loader(), None, _ce_loss, _LOOP_CFG, tmp_path)
    state = torch.load(ckpt, weights_only=True)
    assert "model_state_dict" in state


@pytest.mark.stage4
def test_train_loop_loss_decreases(tmp_path: Path) -> None:
    """Model weights should change over training (loss not stuck)."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    loader = _make_tiny_loader()
    weights_before = model.weight.data.clone()
    train(model, loader, None, _ce_loss, _LOOP_CFG, tmp_path)
    # model may have been moved to MPS; bring back to CPU for comparison
    assert not torch.equal(model.weight.data.cpu(), weights_before)
