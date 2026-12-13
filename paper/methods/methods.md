# Methods — Disentangled Self-Supervised Learning for Marine Novelty Detection

**Author:** Sarthak Hans  
**Course:** CAP 6415 / FAU DIS Research  
**Date:** 2026-12-12  
**Status:** Draft — reflects the system as actually implemented; see §9 for open issues.

> **Ground-truth policy.** Every number in this document traces to a source file listed
> in parentheses. Nothing is estimated or computed from memory.

---

## 1. Overview

We study whether a self-supervised encoder trained to separate *acoustic content*
(biology) from *recording context* (site, hydrophone, gain) detects **unknown** marine
sounds better than a standard single-embedding SimCLR encoder or Google's Perch 2.0
baseline. The design borrows the two-head split from CDPAM (Manocha et al., 2021):
one shared encoder whose 512-dimensional embedding is partitioned into a 256-dimensional
biology head h_bio and a 256-dimensional site head h_site, each trained with a different
contrastive positive-pair rule.

---

## 2. Dataset

### 2.1 Source

The Detection and Classification of Large-scale Delphinid Events (DCLDE) 2027
killer-whale dataset (NOAA NCEI, DOI 10.25921/15ey-mh50).  
GCS bucket: `gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/`

### 2.2 Annotation inventory

The collated annotation file (`Annotations.csv`) contains **207,574 bounding-box rows**
across 10 providers. The distribution after loading and before any filtering is shown
below (`configs/data.yaml`):

| Provider | Annotation rows | Native sample rate | Annotation strength |
|---|---|---|---|
| DFO_CRP | 158,874 | 16 kHz | weak |
| JASCO_VFPA | 12,517 | 64 kHz | weak |
| DFO_WDLP | 10,408 | 192 kHz | weak |
| UAF_NGOS | 10,113 | 24 kHz | weak (**held-out provider**) |
| SIMRES | 4,018 | 128 kHz | **strong** |
| SIO | 2,795 | 200 kHz | weak |
| ONC | 2,706 | 64 kHz | weak |
| OrcaSound | 2,398 | 20 kHz | weak |
| JASCO_VFPA_ONC | 2,078 | 64 kHz | weak |
| SMRUConsulting | 1,667 | 250 kHz | weak |

**Strong vs. weak:** A provider is *strong* if it uses continuous/exhaustive annotation,
so unlabeled time is true background. Only SIMRES qualifies; all others are
detector-driven or partial (`configs/data.yaml:annotation_strength`). Background
windows are sampled exclusively from SIMRES deployments.

### 2.3 Class taxonomy

Ecotype codes confirmed from the Nature data descriptor and the DFO-CRP dataset
description PDF. The classes used in training and evaluation are:

| Label | Meaning | Count in windows.parquet |
|---|---|---|
| HW | Humpback whale | 14,701 |
| KW_SRKW | Southern Resident killer whale | 9,569 |
| AB | Ambient/background (labelled) | 4,848 |
| KW_TKW | Bigg's (Transient) killer whale | 4,342 |
| KW | Killer whale (undifferentiated) | 3,330 |
| KW_NRKW | Northern Resident killer whale | 1,845 |
| background | True background (SIMRES only) | 1,536 (train only) |
| **KW_OKW** | **Offshore killer whale — hidden (near)** | 1,931 (test only) |
| **UndBio** | **Undetermined biological — hidden (far)** | 8,300 (test only) |
| KW_SAR | Southern Alaska Resident (held-out provider) | in test only |

(Source: `src/dislib/data/CLAUDE.md` split counts, verified against parquet.)

**Hidden classes:** KW_OKW and UndBio never appear in training (`is_hidden=True`).  
**Held-out provider:** UAF_NGOS never appears in training (`is_heldout_provider=True`).

### 2.4 Shared bandwidth

The lowest usable frequency across all providers is 8 kHz (DFO_CRP records at 16 kHz
sample rate). To retain all 10 providers — DFO_CRP represents 76% of raw annotations
— the shared low-pass cutoff is set to **8 kHz** (`configs/data.yaml:shared_lowpass_hz:
8000`). All audio is resampled to 32 kHz before processing; the 8 kHz cutoff is
enforced by setting f_max=8000 in the spectrogram (see §4).

---

## 3. Window construction and splits

### 3.1 Windows

Each annotated event is centred in a **5-second window** at the original source audio
offset (`window_length_s: 5.0` in resolved training configs). Windows are identified by
a stable string key `{provider}_{file_stem}_{start_ms}`. After filtering and splitting,
the window table contains **87,291 rows** (`src/dislib/data/CLAUDE.md`; this count
supersedes the 70,013 figure in Perch embedding metadata, which reflects only the
GCS-downloadable subset — see §9, deviation D-1).

Window table schema: `data/processed/windows.parquet`, columns window_id, gcs_key,
start_s, end_s, label, event_id, provider, deployment, orig_sr, annotation_strength,
split, is_hidden, is_heldout_provider (`src/dislib/data/schema.py`).

### 3.2 Split strategy

Splits are **grouped by deployment** to prevent data leakage (consecutive windows from
the same deployment are near-duplicates sharing the same recorder and location).

The daily time-bucket refinement (`deployment_time_bucket: D` in `configs/data.yaml`)
produces daily bucket keys; the split algorithm groups by those keys before making
train/val/test assignments (`src/dislib/data/splits.py`).

**Forced-out rule:** Any deployment containing at least one hidden-class or
held-out-provider window is assigned entirely to test. This exiles a large fraction of
deployments (KW_OKW and UndBio span many deployments), producing an atypical split
ratio (`src/dislib/data/CLAUDE.md`):

| Split | Windows | Deployments |
|---|---|---|
| train | 40,171 | 390 |
| val | 8,677 | 84 |
| test | 38,443 | 387 |

Provider breakdown by split (`src/dislib/data/CLAUDE.md`):

| Provider | train | val | test | notes |
|---|---|---|---|---|
| DFO_CRP | 20,362 | 4,861 | 25,890 | 76% of raw annotations |
| DFO_WDLP | 4,483 | 1,295 | 603 | |
| JASCO_VFPA | 6,794 | 1,049 | 2,493 | |
| JASCO_VFPA_ONC | 1,005 | 148 | 306 | |
| ONC | 362 | 137 | 1,187 | |
| OrcaSound | 1,726 | 16 | 219 | only 16 val windows |
| SIMRES | 3,794 | 652 | 630 | sole background source |
| SIO | 1,645 | 519 | 520 | |
| SMRUConsulting | 0 | 0 | 1,196 | entirely in test |
| UAF_NGOS | 0 | 0 | 5,399 | held-out provider |

**Schema assertion:** `schema.validate()` checks (a) unique window_id, (b) no deployment
spans more than one split, (c) no `is_hidden` or `is_heldout_provider` row has
`split="train"`, (d) background rows come only from strong (SIMRES) providers.

---

## 4. Feature extraction

All audio is resampled to **32 kHz** mono. Training and evaluation use **pre-cached
log-mel spectrograms** stored in sharded `.npz` files under `data/features/spectrograms/`
(`cache:spectrograms_dir` in resolved configs).

Spectrogram parameters (`configs/features.yaml` and confirmed in all resolved training
configs):

| Parameter | Value |
|---|---|
| Sample rate | 32,000 Hz |
| FFT size (n_fft) | 1,024 |
| Hop length | 320 (10 ms) |
| Mel bins (n_mels) | 128 |
| Frequency min (f_min) | 0 Hz |
| Frequency max (f_max) | 8,000 Hz |
| Scale | log-mel (kind: log_mel) |
| Window length | 5 s → 500 frames |

This produces spectrograms of shape `[128, 500]` (mels × frames). The f_max=8000 Hz
upper bound enforces the shared bandwidth constraint (§2.4) at the feature level.

**Perch baseline exception:** Perch 2.0 accepts raw 32 kHz waveforms (5 s = 160,000
samples) and computes its own internal spectrogram. It is therefore evaluated from
`data/features/waveforms/` and not from the log-mel cache.

---

## 5. Model architecture

### 5.1 Shared encoder

**ResNet18** (timm library, `timm_model: resnet18`) with:
- `pretrained: false` (random initialisation)
- `in_channels: 1` (single-channel spectrogram input)
- Output: 512-dimensional embedding vector

The backbone is taken from `src/dislib/models/resnet.py` via `timm.create_model`.

### 5.2 BioSite model (disentangled heads)

Defined in `src/dislib/models/biosite.py`:

```
waveform (not used) / spectrogram [B, 1, 128, 500]
         ↓
   ResNet18 encoder
         ↓
      BN1d(512)        ← BatchNorm on the full 512-dim embedding
         ↓
  h_bio = z[:, :256]   h_site = z[:, 256:]
         ↓                       ↓
  ProjectionHead       ProjectionHead
  (256 → 512 → 128)   (256 → 512 → 128)
         ↓                       ↓
      z_bio (128)             z_site (128)
```

The BatchNorm is applied to the full 512-dimensional vector **before** the split
(`biosite.py:98`). Each projection head is a two-layer MLP with ReLU and no final
activation (`src/dislib/models/heads.py`).

Projector configuration (`configs/train/biosite.yaml`, confirmed in resolved configs):
`hidden_dim: 512, out_dim: 128`.

### 5.3 SimCLR model (single-embedding baseline)

Same ResNet18 encoder with a single ProjectionHead (512 → 512 → 128). Defined in
`scripts/s5_train_simclr.py`. Projector: `hidden_dim: 512, out_dim: 128`.

### 5.4 Perch 2.0 baseline

Google's Perch 2.0 model (wrapper in `src/dislib/models/perch.py`). Accepts 32 kHz
5-second waveform batches and returns fixed 1,536-dimensional embeddings. Ran on
Colab; git commit recorded as `unknown` in embedding metadata.

### 5.5 Supervised baseline

Same ResNet18 encoder, trained with cross-entropy on the 7 seen-class labels. Provides
a sanity-check ceiling on linear separability. Run dir:
`outputs/runs/20261206_214540_supervised/`.

---

## 6. Data augmentation

### 6.1 Augmentation pipeline (spectrogram-domain)

Both `s5_train_simclr.py` and `s7_train_biosite.py` load **pre-cached log-mel
spectrograms** (not raw waveforms) and apply spectrogram-domain augmentation via the
internal `_augment_spec` function (defined in each training script):

1. **Per-bin gain** (±`gain_db` dB): a random gain value drawn uniformly from
   `[-gain_db, +gain_db]` is applied independently per mel bin. This is a
   per-bin multiplicative perturbation in dB space. `gain_db: 12.0` in all resolved
   configs.  
   *Note:* This corrects an earlier global-gain approach that was cancelled by
   ResNet BatchNorm (documented in `docs/paper-notes.md`; fix applied at commit
   4a20c8f).

2. **Random EQ** (`random_eq: true`, `eq_db: 12.0`): a smooth random frequency-band
   amplitude envelope is applied across the mel axis. Simulates the frequency response
   variation of different hydrophone types and placements.

3. **SpecAugment** (`specaugment_time_masks: 2`, `specaugment_freq_masks: 1`):
   two time-axis masks and one frequency-axis mask are applied to the spectrogram
   (`src/dislib/audio/augment.py:spec_augment`).

**Foreign noise mix: not applied.** Foreign noise mixing is a waveform-domain operation
that requires raw audio. Because the training scripts operate on pre-cached spectrograms,
noise mixing was not performed. The `foreign_noise_mix: true` and `noise_snr_db: 8.0`
keys that appear in the BioSite v1 resolved config (`outputs/runs/20261209_004450_biosite/
config.resolved.yaml`) are therefore inert — the training script does not call the
waveform-domain noise-mix code path. Both SimCLR and BioSite share this limitation
equally; the comparison is internally consistent.

**No pitch shift.** Pitch shift is explicitly excluded; frequency is a species cue.

### 6.2 Positive-pair construction

The two training objectives differ only in how augmentation seeds are assigned:

| Mode | Positive pair rule | Implementation |
|---|---|---|
| **bio / SimCLR** | Same spectrogram window, two **independent** augmentation seeds | `rng_a ≠ rng_b`; different random draws for gain + EQ |
| **site** | Two **different** windows from the same deployment, **shared** augmentation seed | `rng_a = rng_b = shared_seed`; same gain + EQ envelope applied to both windows |

For the site objective, the training script searches the current batch for windows that
share a deployment ID (true recording-condition pairs). When no within-batch partner
exists (batch_size=64, ~390 training deployments → most batches have zero genuine
partners), a synthetic fallback is used: two independently drawn windows from the same
deployment are paired with an identical synthetic channel augmentation. This is the
CDPAM design. With 123 of 861 total deployments having ≤5 windows (21 singleton
deployments), synthetic fallbacks are common (`src/dislib/data/CLAUDE.md`).

---

## 7. Training procedure

### 7.1 Loss function

**NT-Xent (Normalised Temperature-Scaled Cross-Entropy):** for a batch of B pairs,
embeddings are L2-normalised, a 2B × 2B cosine similarity matrix is computed, divided
by temperature τ, and the cross-entropy is taken with the positive target (the
augmented partner). Defined in `src/dislib/losses/ntxent.py`.

For BioSite, two NT-Xent terms are computed (one per head) and summed with equal weight
(`loss_weight: 1.0` for both heads in resolved config). Decorrelation between h_bio and
h_site (`decorrelation:enabled: false`) was not applied.

### 7.2 Hyperparameters

The following parameters are taken from the actual resolved configs — the files written
at training time, not the current YAML templates.

| Setting | Supervised | SimCLR | BioSite v1 |
|---|---|---|---|
| Resolved config | `outputs/runs/20261206_214540_supervised/` | `outputs/runs/20261212_185007_simclr/config.resolved.yaml` | `outputs/runs/20261209_004450_biosite/config.resolved.yaml` |
| Batch size | 128 | 256 | 64 |
| Learning rate | 3e-4 | 1e-3 | 1e-3 |
| Weight decay | 1e-4 | 1e-6 | 1e-6 |
| Epochs | 30 | 150 | 150 |
| Warmup epochs | 2 | 5 | 5 |
| LR scheduler | cosine | cosine | cosine |
| Optimizer | AdamW | AdamW | AdamW |
| AMP (mixed precision) | true | false | false |
| Temperature (τ) | — | 0.5 | **0.2** (both heads) |
| Seed | 0 | 0 | 0 |
| Projector | — | 512→512→128 | 256→512→128 (each head) |
| num_workers | 4 | 4 | 0 (macOS MPS) |

**BioSite v1 temperature note:** the current `configs/train/biosite.yaml` shows
`temperature: 0.5`, but the resolved config written during the actual training run
shows `temperature: 0.2` for both heads. The value **0.2** reflects what was trained.

### 7.3 Hardware and runtime

Training runs locally on an Apple M5 Pro (MPS, 24 GB unified memory). AMP is disabled
for SimCLR and BioSite (MPS does not support FP16 at the time of these runs). Supervised
training used AMP (true) and ran ≈15 min; SimCLR and BioSite each ran ≈ 7–8 hours for
150 epochs.

### 7.4 Checkpoint selection

Best checkpoints (`best.pt`) are selected by **lowest validation NT-Xent loss** on
augmented pairs. The validation set contains **0 KW_OKW and 0 UndBio windows** (all
hidden-class windows are forced to test), so val loss measures contrastive quality on
seen classes only. This is decoupled from the paper's primary metric (novelty AUROC).
Empirically, `best.pt` (epoch ≈25) has lower novelty AUROC than `last.pt` (epoch 150)
for BioSite v1 (`docs/paper-notes.md`).

---

## 8. Evaluation protocol

All evaluation is implemented in `src/dislib/eval/run_eval.py` and applied identically
to every encoder. Embedding files must have `window_id` aligned with
`data/processed/windows.parquet` before metrics are computed.

### 8.1 kNN novelty detection

**Score:** mean Euclidean distance to the k=20 nearest training-set
known-class neighbours, computed with `sklearn.neighbors.NearestNeighbors`
(`src/dislib/eval/novelty.py:knn_distance_scores`). Higher distance = more novel.

**Positive class (novel):** test windows with `is_hidden=True`.  
**Negative class (known):** test windows with `is_hidden=False AND is_heldout_provider=False`.

(The heldout-provider exclusion from the negative set is implemented at
`run_eval.py:481`: `neg_mask = ~is_hidden & ~is_heldout_provider`.)

**Metrics reported:**
- `novelty_auroc_near`: AUROC(known vs KW_OKW) — Offshore killer whale, acoustically
  similar to Residents
- `novelty_auroc_far`: AUROC(known vs UndBio) — Undetermined biological, acoustically
  dissimilar
- `fpr_at_95tpr`: false-positive rate at 95% true-positive rate (pooled hidden classes)

**Bootstrap CIs:** n_boot=1,000, seed=42, 95% (`configs/eval.yaml`).

### 8.2 Linear probes

Implemented in `src/dislib/eval/probes.py` using
`LogisticRegression(solver='lbfgs', C=1.0, max_iter=1000)`:

- **heldout_provider_f1:** fit on training-split embeddings with known-class labels;
  macro-F1 evaluated separately on (a) seen-provider test windows and (b) UAF_NGOS
  held-out-provider test windows. Reports cross-site generalisation.
- **provider_leakage:** 3-fold stratified CV accuracy predicting provider ID from the
  embedding. Lower is better for h_bio (we want biology, not site identity).
- **species_from_site:** 3-fold stratified CV accuracy predicting species label from the
  h_site embedding. Lower is better (we want site, not biology, in h_site).

### 8.3 Novelty clustering

HDBSCAN is run on the top-10% most novel test windows (by kNN score). Parameters:
`min_cluster_size: 25, min_samples: 10` (`configs/eval.yaml`). Cluster purity is
computed for `is_hidden=True` windows only.

### 8.4 Discovery curve

Windows and clusters are ranked by novelty score. The discovery curve measures expert
review effort required to find each hidden class. Metric: AUC of the ranked-windows
discovery curve, reported for each hidden class separately and jointly.

### 8.5 Site correction for baselines

For Perch and supervised baselines, per-deployment mean subtraction is applied before
kNN: each embedding has its deployment's training-set centroid subtracted. This removes
the strongest recording-condition bias without requiring a learned site head.

---

## 9. Known deviations and open issues

The following deviations from the design spec are recorded so they can be addressed
before final reporting. Each is cross-referenced to CALLOUTS.md.

### D-1. Window count discrepancy [VERIFY]

The window table contains 87,291 rows (`src/dislib/data/CLAUDE.md`), but the Perch
embedding metadata records `n_windows: 70,013`. The discrepancy likely reflects that
84 DFO_WDLP audio files are absent from the public GCS bucket (documented as `gcs-key
path bug` in memory/), so Perch only embedded GCS-available windows. All other models
are trained and evaluated on the full 87,291-window parquet. Confirm Perch window count
before including in the comparison table.

### D-2. BioSite v1 temperature (C-002 downstream)

The BioSite v1 run used τ=0.2 (both heads), not τ=0.5 as in the current config. All
result files from `outputs/runs/20261209_004450_biosite/` correspond to τ=0.2.

### D-3. AUROC contamination in pre-fix eval runs (C-002)

Older result files (e.g., `biosite_ep150_bio.csv`, `supervised_stage4.csv`,
`simclr_ep150.csv`) were produced before the negative-set bug was confirmed fixed.
Current `run_eval.py:481` applies `neg_mask = ~is_hidden & ~is_heldout_provider`. To
confirm, re-run `evaluate.py` on all embeddings and compare AUROC values; any increase
relative to these files indicates residual contamination.

### D-4. SimCLR epoch seed never updated (C-003 — BLOCKER)

`scripts/s5_train_simclr.py` calls `train_sampler.set_epoch(epoch)` but never calls
`train_ds.set_epoch(epoch)`. The dataset's internal `_epoch` counter stays at 0, so
all 150 epochs train on the same augmented pairs. The `simclr_ep150` results are
therefore based on a less-diverse augmentation regime than intended. Retrain required.

### D-5. Batch-size asymmetry (C-008)

SimCLR: batch=256 (510 in-batch negatives per anchor).  
BioSite: batch=64 (126 in-batch negatives). NT-Xent quality scales with the number of
negatives, giving SimCLR a structural advantage. A fair comparison requires BioSite at
batch=256.

### D-6. h_bio near-collapse (C-005)

`embedding_std_mean` for `biosite_bio_ep150` = 0.0086 versus 0.213 for supervised and
89.68 for SimCLR (`outputs/results/biosite_bio_ep150.csv`). The 10-agent review found
255/256 dimensions of h_bio have per-dimension standard deviation <0.01. kNN distances
in an effectively 1-dimensional space are near-random, explaining the AUROC ≈ 0.51–0.56.

### D-7. Single seed (C-009)

All trained models use seed=0. Bootstrap CIs in the result CSVs are within-run (over
the test set), not across training seeds. A reviewer will require ≥3 seeds.

### D-8. Single held-out provider (C-010)

Only UAF_NGOS is withheld. Leave-one-provider-out over ≥3 providers is the standard
for site-generalisation claims.

### D-9. Checkpoint selection criterion (C-017)

`best.pt` is selected by val NT-Xent loss. For BioSite v1, `last.pt` (epoch 150) has
higher novelty AUROC (0.564) than `best.pt` (epoch ≈25, AUROC 0.509). All "best"
result files in `outputs/results/` use `best.pt` unless the filename says `ep150`.

---

## 10. Source file index

| Section | Primary source files |
|---|---|
| Dataset / annotations | `configs/data.yaml`, `src/dislib/data/CLAUDE.md` |
| Window schema | `src/dislib/data/schema.py`, `data/processed/windows.parquet` |
| Split algorithm | `src/dislib/data/splits.py` |
| Feature extraction | `configs/features.yaml`, `src/dislib/audio/features.py` |
| Encoder | `src/dislib/models/resnet.py` (via timm) |
| BioSite model | `src/dislib/models/biosite.py` |
| NT-Xent loss | `src/dislib/losses/ntxent.py` |
| Augmentation | `scripts/s7_train_biosite.py:_augment_spec`, `src/dislib/audio/augment.py` |
| Positive-pair rules | `scripts/s7_train_biosite.py:BioSiteDataset.__getitem__` |
| Resolved training configs | `outputs/runs/20261209_004450_biosite/config.resolved.yaml`, `outputs/runs/20261212_185007_simclr/config.resolved.yaml` |
| Novelty scoring | `src/dislib/eval/novelty.py:knn_distance_scores` |
| Linear probes | `src/dislib/eval/probes.py` |
| Evaluation entry point | `src/dislib/eval/run_eval.py` |
| Eval config | `configs/eval.yaml` |
| Open issues | `paper/CALLOUTS.md` |
