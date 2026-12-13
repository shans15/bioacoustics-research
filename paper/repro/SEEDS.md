# Seeds and randomness record

**Project:** Disentangled SSL for Marine Novelty Detection (FAU DIS)

All current results use a single training seed (seed=0). Multi-seed runs (≥3 seeds)
are planned but not yet complete. See C-009 in CALLOUTS.md.

---

## Per-run seed record

| Run dir | Model | Training seed | Aug seed note |
|---|---|---|---|
| 20261206_214540_supervised | Supervised | 0 | N/A (no augmentation RNG) |
| 20261212_185007_simclr | SimCLR ep150 | 0 | ⚠ BUG: epoch seed never updated (C-003) |
| 20261209_004450_biosite | BioSite v1 | 0 | Per-epoch seed applied correctly |
| 20261211_233016_biosite | BioSite v2 | 0 | Per-epoch seed applied correctly |

---

## Known randomness bug (C-003)

`scripts/s5_train_simclr.py` calls `train_sampler.set_epoch(epoch)` to shuffle the
batch order each epoch, but never calls `train_ds.set_epoch(epoch)`. The `SimCLRDataset`
uses `self._epoch` to seed the augmentation RNG; because `_epoch` stays 0, every epoch
generates identical augmented pairs.

**Impact:** the SimCLR model trained for 150 epochs effectively saw only the epoch-0
augmentations. This is equivalent to training with a fixed augmentation set.

**Fix:** add `train_ds.set_epoch(epoch)` after line ~416 in `s5_train_simclr.py`.
After the fix, retrain from scratch. Current `simclr_ep150.csv` results are under review.

---

## Evaluation seeds

Bootstrap CI computation: `configs/eval.yaml: bootstrap.seed: 42, n_boot: 1000`
HDBSCAN clustering: no random seed set (HDBSCAN is deterministic given the distance metric)

---

## Planned multi-seed runs

After bug fixes (C-002, C-003, C-005):
- Seeds: 0, 1, 2 for each of supervised, SimCLR, BioSite
- Results reported as mean ± bootstrap 95% CI across seeds
