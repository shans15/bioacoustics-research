"""Tests for BioSiteModel and cross_covariance_penalty.

All tests are marked stage7. Uses a tiny encoder to keep tests fast.
"""

from __future__ import annotations

import pytest
import torch

from dislib.models.biosite import BioSiteModel
from dislib.models.tinycnn import TinyCNN
from dislib.losses.decorrelation import cross_covariance_penalty

# ---------------------------------------------------------------------------
# Shared fixtures / constants
# ---------------------------------------------------------------------------

_ENC_CFG = {
    "in_channels": 1,
    "channels": [8, 16],
    "kernel_size": 3,
    "pool": "avg",
    "embedding_dim": 32,
    "dropout": 0.0,
}

_BIO_SITE_CFG = {
    "split": {"bio_dim": 16, "site_dim": 16},
    "projector": {"hidden_dim": 32, "out_dim": 8},
}

_BATCH = 4
_F = 32  # frequency bins
_T = 64  # time frames


@pytest.fixture
def encoder() -> TinyCNN:
    return TinyCNN(_ENC_CFG)


@pytest.fixture
def model(encoder: TinyCNN) -> BioSiteModel:
    return BioSiteModel(encoder, _BIO_SITE_CFG)


@pytest.fixture
def spectrogram_batch() -> torch.Tensor:
    """Random [B, 1, F, T] batch."""
    torch.manual_seed(42)
    return torch.randn(_BATCH, 1, _F, _T)


# ---------------------------------------------------------------------------
# BioSiteModel tests
# ---------------------------------------------------------------------------


@pytest.mark.stage7
def test_biositemodel_forward_returns_all_four_keys(
    model: BioSiteModel, spectrogram_batch: torch.Tensor
) -> None:
    """forward() must return a dict with exactly h_bio, h_site, z_bio, z_site."""
    model.eval()
    with torch.no_grad():
        out = model(spectrogram_batch)
    assert set(out.keys()) == {"h_bio", "h_site", "z_bio", "z_site"}


@pytest.mark.stage7
def test_biositemodel_h_bio_shape(
    model: BioSiteModel, spectrogram_batch: torch.Tensor
) -> None:
    """h_bio must have shape [B, bio_dim]."""
    model.eval()
    with torch.no_grad():
        out = model(spectrogram_batch)
    expected = (_BATCH, _BIO_SITE_CFG["split"]["bio_dim"])
    assert out["h_bio"].shape == torch.Size(expected), (
        f"Expected h_bio shape {expected}, got {tuple(out['h_bio'].shape)}"
    )


@pytest.mark.stage7
def test_biositemodel_h_site_shape(
    model: BioSiteModel, spectrogram_batch: torch.Tensor
) -> None:
    """h_site must have shape [B, site_dim]."""
    model.eval()
    with torch.no_grad():
        out = model(spectrogram_batch)
    expected = (_BATCH, _BIO_SITE_CFG["split"]["site_dim"])
    assert out["h_site"].shape == torch.Size(expected), (
        f"Expected h_site shape {expected}, got {tuple(out['h_site'].shape)}"
    )


@pytest.mark.stage7
def test_biositemodel_z_bio_shape(
    model: BioSiteModel, spectrogram_batch: torch.Tensor
) -> None:
    """z_bio must have shape [B, out_dim]."""
    model.eval()
    with torch.no_grad():
        out = model(spectrogram_batch)
    expected = (_BATCH, _BIO_SITE_CFG["projector"]["out_dim"])
    assert out["z_bio"].shape == torch.Size(expected), (
        f"Expected z_bio shape {expected}, got {tuple(out['z_bio'].shape)}"
    )


@pytest.mark.stage7
def test_biositemodel_z_site_shape(
    model: BioSiteModel, spectrogram_batch: torch.Tensor
) -> None:
    """z_site must have shape [B, out_dim]."""
    model.eval()
    with torch.no_grad():
        out = model(spectrogram_batch)
    expected = (_BATCH, _BIO_SITE_CFG["projector"]["out_dim"])
    assert out["z_site"].shape == torch.Size(expected), (
        f"Expected z_site shape {expected}, got {tuple(out['z_site'].shape)}"
    )


@pytest.mark.stage7
def test_biositemodel_h_bio_and_h_site_concatenate_to_encoder_output(
    encoder: TinyCNN,
    model: BioSiteModel,
    spectrogram_batch: torch.Tensor,
) -> None:
    """torch.cat([h_bio, h_site], dim=1) must equal the raw encoder output h."""
    encoder.eval()
    model.eval()
    with torch.no_grad():
        h_raw = encoder(spectrogram_batch)
        out = model(spectrogram_batch)
    h_reconstructed = torch.cat([out["h_bio"], out["h_site"]], dim=1)
    assert h_reconstructed.shape == h_raw.shape
    assert torch.allclose(h_reconstructed, h_raw, atol=1e-6), (
        "Concatenated h_bio + h_site does not match raw encoder output"
    )


# ---------------------------------------------------------------------------
# cross_covariance_penalty tests
# ---------------------------------------------------------------------------


@pytest.mark.stage7
def test_cross_covariance_penalty_returns_scalar() -> None:
    """cross_covariance_penalty must return a 0-dim (scalar) tensor."""
    torch.manual_seed(0)
    h_bio = torch.randn(16, 8)
    h_site = torch.randn(16, 8)
    penalty = cross_covariance_penalty(h_bio, h_site)
    assert penalty.ndim == 0, f"Expected scalar, got shape {penalty.shape}"


@pytest.mark.stage7
def test_cross_covariance_penalty_uncorrelated_inputs_near_zero() -> None:
    """Independent random vectors should give a near-zero cross-covariance penalty.

    With a large batch of i.i.d. standard normal draws the cross-covariance
    matrix concentrates around zero; the normalised penalty should be small.
    """
    torch.manual_seed(7)
    B = 2048
    h_bio = torch.randn(B, 16)
    h_site = torch.randn(B, 16)
    penalty = cross_covariance_penalty(h_bio, h_site)
    assert penalty.item() < 0.5, (
        f"Expected near-zero penalty for uncorrelated inputs, got {penalty.item():.4f}"
    )


@pytest.mark.stage7
def test_cross_covariance_penalty_correlated_inputs_positive() -> None:
    """Perfectly correlated h_site = h_bio should yield a strictly positive penalty."""
    torch.manual_seed(3)
    h_bio = torch.randn(32, 8)
    h_site = h_bio.clone()  # perfect correlation
    penalty = cross_covariance_penalty(h_bio, h_site)
    assert penalty.item() > 0.0, (
        f"Expected positive penalty for perfectly correlated inputs, got {penalty.item()}"
    )


@pytest.mark.stage7
def test_cross_covariance_penalty_nonnegative() -> None:
    """The penalty must always be >= 0 (it is a sum of squares)."""
    torch.manual_seed(99)
    for _ in range(10):
        h_bio = torch.randn(16, 6)
        h_site = torch.randn(16, 10)
        penalty = cross_covariance_penalty(h_bio, h_site)
        assert penalty.item() >= 0.0, (
            f"Penalty is negative: {penalty.item()}"
        )

# ---------------------------------------------------------------------------
# Additional tests from QA review
# ---------------------------------------------------------------------------


@pytest.mark.stage7
def test_biositemodel_proj_bio_and_proj_site_are_distinct_instances(
    model: BioSiteModel,
) -> None:
    """proj_bio and proj_site must be distinct nn.Module instances.

    If __init__ accidentally assigned self.proj_site = self.proj_bio, every
    shape test would still pass but z_bio and z_site would always be identical,
    defeating disentanglement entirely.
    """
    assert model.proj_bio is not model.proj_site, (
        "proj_bio and proj_site must be separate instances, not the same object"
    )


@pytest.mark.stage7
def test_biositemodel_z_bio_and_z_site_differ_given_different_inputs(
    model: BioSiteModel, spectrogram_batch: torch.Tensor
) -> None:
    """z_bio and z_site must not be identical tensors.

    With bio_dim == site_dim (both 16), a shared projector would produce
    identical z_bio / z_site for the same input.  Verify they differ.
    """
    model.eval()
    with torch.no_grad():
        out = model(spectrogram_batch)
    assert not torch.allclose(out["z_bio"], out["z_site"]), (
        "z_bio and z_site are identical — proj_bio and proj_site may be the same object "
        "or were initialised with the same weights and are indistinguishable"
    )


@pytest.mark.stage7
def test_biositemodel_raises_on_dim_mismatch() -> None:
    """BioSiteModel must raise ValueError when bio_dim + site_dim != encoder.embedding_dim.

    TinyCNN exposes its output dimension via encoder.fc.out_features (embedding_dim=32).
    Requesting bio_dim=10, site_dim=10 (sum=20 != 32) must be caught at construction.
    """
    from dislib.models.tinycnn import TinyCNN

    encoder = TinyCNN(_ENC_CFG)  # embedding_dim=32
    bad_cfg = {
        "split": {"bio_dim": 10, "site_dim": 10},  # 10+10=20 != 32
        "projector": {"hidden_dim": 32, "out_dim": 8},
    }
    with pytest.raises(ValueError, match="does not match the encoder"):
        BioSiteModel(encoder, bad_cfg)


@pytest.mark.stage7
def test_cross_covariance_penalty_raises_on_single_sample() -> None:
    """cross_covariance_penalty must raise ValueError for B=1 (undefined covariance)."""
    h_bio = torch.randn(1, 8)
    h_site = torch.randn(1, 8)
    with pytest.raises(ValueError, match="B >= 2"):
        cross_covariance_penalty(h_bio, h_site)


@pytest.mark.stage7
def test_cross_covariance_penalty_scale_independent_of_batch_size() -> None:
    """The penalty should be approximately the same across different batch sizes.

    With the new normalisation (/ D_bio*D_site rather than / B^2), the expected
    value under i.i.d. standard normal draws is O(1/(B-1)) -- it shrinks slowly
    with B, not quadratically.  The ratio of penalties at B=64 vs B=512 should
    be much less than 64x (which would be the old quadratic ratio).
    """
    torch.manual_seed(5)
    h_bio_small = torch.randn(64, 16)
    h_site_small = torch.randn(64, 16)
    p_small = cross_covariance_penalty(h_bio_small, h_site_small).item()

    torch.manual_seed(5)
    h_bio_large = torch.randn(512, 16)
    h_site_large = torch.randn(512, 16)
    p_large = cross_covariance_penalty(h_bio_large, h_site_large).item()

    ratio = p_small / p_large
    # Under the old formula ratio would be ~(512/64)^2 = 64x.
    # Under the new formula it should be ~512/64 = 8x (the 1/B-1 factor).
    # We assert ratio < 20 to confirm it is NOT quadratic.
    assert ratio < 20, (
        f"penalty ratio small/large batch = {ratio:.1f}x — unexpectedly large, "
        f"suggesting batch-size-dependent scaling is not fixed "
        f"(p_small={p_small:.6f}, p_large={p_large:.6f})"
    )
