# Training Code — Known Issues (found Dec 2026)

Findings from systematic code review after 150-epoch bio/site run
(`outputs/runs/20261209_004450_biosite/`). All five issues below are
root-cause confirmed, not guesses.

---

## 1. NT-Xent only protects z — h collapses freely (highest impact)

**File:** `s7_train_biosite.py`, `losses/ntxent.py`

NT-Xent normalises the **projected** z (128-d) before computing
loss. The **encoder output** h_bio / h_site (256-d each) has no
variance term. The projector MLP learns to amplify the 1 surviving
dimension of a collapsed h into usable z — meaning loss can be low
even when 255/256 dims of h are dead.

Observed: 255/256 collapsed dims throughout epochs 20–150. kNN acc
still ~0.59 because 1 live dim carries species signal.

**Fix:** Add a VICReg-style variance term directly on h_bio and h_site:

```python
def variance_loss(h: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    std = torch.sqrt(h.var(dim=0) + 1e-4)
    return F.relu(gamma - std).mean()

loss = loss + lambda_var * (variance_loss(h_bio) + variance_loss(h_site))
```

A simpler alternative: add `nn.BatchNorm1d(emb_dim)` after the final
`nn.Linear` in `models/resnet.py` so h is normalised at the source.

---

## 2. `foreign_noise_mix: true` is silently ignored — a bug

**File:** `s7_train_biosite.py:131–148` (`_augment_spec`)

`configs/train/biosite.yaml` sets `foreign_noise_mix: true` and
`noise_snr_db: 8.0`. `_augment_spec` applies gain + EQ + SpecAugment
only. It never calls `foreign_noise_mix` because that function
operates on waveforms and the biosite script works entirely in
spectrogram space. The yaml key has no effect.

This weakens the site signal: foreign noise from the same deployment
is one of the most realistic site-condition cues, and the site head
never sees it.

**Fix:** Either implement noise mixing in log-spec domain (additive
noise log-spec ≈ log(signal + noise)), or pre-compute noisy
spectrograms as a separate cache key. For now, remove the misleading
keys from biosite.yaml until a spec-domain solution is in place.

---

## 3. Decorrelation penalty is disabled

**File:** `configs/train/biosite.yaml`, `losses/decorrelation.py`

`decorrelation.enabled: false` — the cross-covariance penalty between
h_bio and h_site is fully implemented and correct but switched off.
Without it, the shared encoder can freely put the same information
into both h_bio and h_site. The two heads are only separated by which
256 dims they draw from.

The 0.724 provider_leakage on h_bio (vs 0.919 for SimCLR) shows the
disentanglement is working from the loss structure alone, but enabling
decorrelation should push it lower.

**Fix:** Set `decorrelation.enabled: true` and start with
`weight: 0.01`. Tune upward if provider_leakage on h_bio doesn't
continue to fall.

---

## 4. Temperature 0.2 is too aggressive for batch_size 64

**File:** `configs/train/biosite.yaml`

NT-Xent at temperature=0.2 with batch_size=64 gives 127 negatives per
positive in the similarity matrix. Original SimCLR used 0.2 with
batch_size=4096 (8192 negatives). With 64x fewer negatives the
softmax is noisy, the gradient signal is weak, and collapse is more
likely.

**Fix:** Raise temperature to 0.5 for batch_size=64. If batch_size is
increased to 256 (which is better anyway for site-positive matching),
0.3–0.4 is appropriate.

---

## 5. No BN on encoder output h

**File:** `models/resnet.py:35`

```python
self.proj = nn.Linear(backbone_dim, emb_dim)  # no BN
```

The ResNet backbone has BN throughout its convolutional layers, but
the final `Linear(512 → 512)` mapping to h has no BN. Combined with
issue #1 (no variance term), h is free to become degenerate from
epoch 1.

The `ProjectionHead` has BN only on its hidden layer (not output).
h enters `ProjectionHead` un-normalised.

**Fix (simplest):** Add after the linear in `ResNetEncoder.forward`:

```python
self.h_bn = nn.BatchNorm1d(emb_dim)
...
return self.h_bn(self.proj(self.dropout(self.backbone(x))))
```

---

## Priority order for next training run

1. Add variance term on h_bio + h_site (issue #1) — eliminates collapse
2. Add BN on encoder output (issue #5) — prevents h degeneracy from init
3. Raise temperature to 0.5 (issue #4) — better gradient signal
4. Enable decorrelation (issue #3) — push provider_leakage lower
5. Fix or remove `foreign_noise_mix` from yaml (issue #2) — stop silent no-ops

Expected impact of 1+2+3: far-novelty AUROC 0.587 → 0.65–0.70+.
