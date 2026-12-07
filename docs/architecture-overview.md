# Disentangled SSL for Marine Novelty Detection — Architecture Overview

_Last updated: 2026-11-23_

---

## 1. Research Question & Core Idea

**Question:** Does a self-supervised encoder trained to separate *what made a sound*
(biology) from *how it was recorded* (site, hydrophone, gain) detect **unknown** marine
sounds — and hold up at **unseen sites** — better than (a) Google's Perch 2.0 and
(b) a plain single-embedding SimCLR encoder?

**Core idea (from CDPAM):** One shared encoder whose output is split into two
embeddings, each trained with a different contrastive positive-pair rule:

| Head     | Positive pair rule                                                  | Learns               |
|----------|---------------------------------------------------------------------|----------------------|
| `h_bio`  | Same window, two *independent* channel augmentations (CDPAM)        | What made the sound  |
| `h_site` | Two *different* events sharing the same deployment / channel        | How it was recorded  |

**Dataset:** DCLDE 2027 killer whale dataset — ~225k bounding-box annotations, 1.6 TB
audio, 10 providers, 23 locations.  Hidden classes: `KW_OKW` (offshore, "near") and
`UndBio` ("far").  Held-out provider: `UAF_NGOS`.  Shared bandwidth: 8 kHz (keeps
DFO_CRP, which is 76 % of annotations).

---

## 2. Design Principles

1. **One frozen window table.** `data/processed/windows.parquet` is created once in
   stage 2 and never edited.  Every model is evaluated against exactly these rows.
2. **One eval entry point.** `src/dislib/eval/run_eval.py` → `evaluate()` takes any
   embeddings file and returns the full metrics table.
3. **Hidden classes and held-out provider never touch training.** Enforced by
   assertions in the data loaders, not convention.
4. **Splits grouped by deployment** — neighbouring windows are near-duplicates.
5. **Config over constants.** All paths, sample rates, hyperparameters in
   `configs/*.yaml`.  No magic numbers in `src/`.
6. **Raw audio is transient.** Download → process → save arrays → delete raw audio.
7. **Reproducible runs.** Seed everything; every run writes resolved config + git
   commit hash next to its outputs.

---

## 3. Repository Layout

```
dis-bioacoustics/
├── configs/
│   ├── data.yaml            # bucket, providers, hidden classes, bandwidth
│   ├── features.yaml        # 32 kHz, log-mel 128 bins, 8 kHz f_max
│   ├── eval.yaml            # kNN k=20, near/far class names, probe settings
│   ├── model/
│   │   ├── tinycnn.yaml     # channels [32,64,128], emb_dim 256
│   │   └── resnet18.yaml    # timm resnet18, 1-channel, emb_dim 512
│   └── train/
│       ├── supervised.yaml  # 30 epochs, AdamW, cosine, AMP
│       ├── simclr.yaml      # 100 epochs, temp 0.2, proj 512→128
│       └── biosite.yaml     # both heads, two temperatures, loss weights
├── scripts/                 # thin CLIs; all logic in src/
│   ├── s1_fetch_annotations.py
│   ├── s2_select_and_download.py
│   ├── s2_build_windows.py
│   ├── s2_cache_features.py
│   ├── s3_embed_perch.py
│   ├── s4_train_supervised.py
│   ├── s5_train_simclr.py
│   ├── s7_train_biosite.py
│   ├── embed.py             # any checkpoint → embeddings file
│   └── evaluate.py          # any embeddings file → metrics table
├── src/dislib/
│   ├── paths.py             # DIS_DATA_ROOT env var resolution
│   ├── config.py            # YAML loading + dataclasses
│   ├── data/
│   │   ├── gcs.py           # anonymous GCS client
│   │   ├── annotations.py   # load CSV, merge overlapping boxes into events
│   │   ├── windows.py       # events → 5 s windows; background sampling
│   │   ├── splits.py        # grouped-by-deployment split
│   │   ├── schema.py        # WindowTable schema + validate()
│   │   └── datasets.py      # SupervisedDataset, PairDataset (simclr/bio/site)
│   ├── audio/
│   │   ├── io.py            # load, mono, resample, crop/pad (soundfile)
│   │   ├── bandwidth.py     # zero-phase Butterworth low-pass at 8 kHz
│   │   ├── features.py      # log-mel / linear / PCEN (librosa)
│   │   └── augment.py       # time crop, gain, random EQ, noise mix, SpecAugment
│   ├── models/
│   │   ├── tinycnn.py       # Conv+BN+ReLU+MaxPool stack → global avg pool → fc
│   │   ├── resnet.py        # timm ResNet18, in_chans=1, num_classes=0
│   │   ├── heads.py         # ProjectionHead (MLP) + LinearProbe
│   │   ├── biosite.py       # encoder → split h_bio / h_site + two projectors [STUB]
│   │   └── perch.py         # Perch 2.0 wrapper [STUB — needs JAX/TF on Colab]
│   ├── losses/
│   │   ├── ntxent.py        # symmetric NT-Xent (SimCLR)
│   │   └── decorrelation.py # cross-covariance penalty h_bio ⊥ h_site [STUB]
│   ├── train/
│   │   ├── loop.py          # generic train(); loss_fn(model, batch); MPS/CUDA/CPU
│   │   ├── monitors.py      # knn_monitor, per_dim_std, alignment_uniformity
│   │   └── schedules.py     # linear warmup → cosine decay (SequentialLR)
│   └── eval/
│       ├── embeddings.py    # write/read .npz + check_alignment
│       ├── novelty.py       # kNN distance scores
│       ├── run_eval.py      # evaluate(emb_path, win_path, cfg) → metrics dict
│       ├── clustering.py    # HDBSCAN on top-novelty windows [STUB]
│       ├── probes.py        # species F1, provider leakage probes [STUB]
│       ├── discovery.py     # discovery curve [STUB]
│       └── report.py        # CSV + summary.md writer [STUB]
└── tests/                   # 100 tests, all green
```

---

## 4. Pipeline Stages

| Stage | Scripts | Input → Output | Gate |
|-------|---------|----------------|------|
| **1 Explore** | `s1_fetch_annotations.py`, `s1_explore.py` | GCS bucket → `data/meta/*.csv`, figures | providers, hidden classes, held-out provider confirmed in `configs/data.yaml` |
| **2 Windows** | `s2_select_and_download.py`, `s2_build_windows.py`, `s2_cache_features.py` | annotations + audio → `windows.parquet`, feature caches | `schema.validate()` passes; spectrogram grid looks right |
| **3 Perch baseline** | `s3_embed_perch.py`, `evaluate.py` | waveforms → `perch.npz` → results row | full metrics table for Perch |
| **4 Supervised** | `s4_train_supervised.py` | spectrograms → checkpoint → embeddings | sane macro-F1 (pipeline sanity check) |
| **5 SimCLR** | `s5_train_simclr.py` | spectrograms → checkpoint → embeddings | kNN monitor rises; provider leakage measured |
| **6 Validate** | (no new script) | compare SimCLR setup with PAM-SimCLR | behaviour consistent with published setup |
| **7 Bio/site** | `s7_train_biosite.py` | spectrograms → `_bio.npz` / `_site.npz` | leakage checks pass; full comparison table |

---

## 5. Data Contracts

### Window table — `data/processed/windows.parquet`

| Column | Type | Meaning |
|--------|------|---------|
| `window_id` | str | `{provider}_{file_stem}_{start_ms}` |
| `gcs_key` | str | source audio object in GCS |
| `start_s`, `end_s` | float | 5.0 s window bounds |
| `label` | str | class name or `background` |
| `event_id` | str\|null | merged event this window is centred on |
| `provider` | str | data provider |
| `deployment` | str | recorder id — the split grouping key |
| `orig_sr` | int | original sample rate (varies within providers) |
| `annotation_strength` | str | `strong` \| `weak` |
| `split` | str | `train` \| `val` \| `test` |
| `is_hidden` | bool | never used in training |
| `is_heldout_provider` | bool | never used in training |

**Invariants enforced by `schema.validate()`:** unique `window_id`; no deployment
crosses splits; no `is_hidden` or `is_heldout_provider` row has `split == "train"`;
background rows come only from strong providers.

### Feature caches — `data/features/`

- `waveforms/` — 32 kHz mono float32, 5 s, sharded `.npz` keyed by `window_id` (Perch input)
- `spectrograms/` — log-mel 128 × ~500, sharded `.npz` (our models' input)

### Embedding files — `data/embeddings/<name>.npz`

Keys: `window_id` (str), `emb` (float32 [N, D]), `meta` (JSON string).
Bio/site produces two files: `<name>_bio.npz`, `<name>_site.npz`.
`eval/embeddings.py` enforces row-order alignment against the window table before
any metric runs.

---

## 6. Evaluation Metrics

All encoders go through `run_eval.evaluate()`:

| Metric | Definition |
|--------|------------|
| `novelty_auroc_near` | kNN distance AUROC; hidden (Offshore) vs known test rows |
| `novelty_auroc_far` | Same; far hidden class (UndBio) vs known |
| `fpr_at_95tpr` | FPR at 95 % TPR on the same scores |
| `cluster_purity` | HDBSCAN on top-novelty windows; purity per hidden class |
| `heldout_provider_f1` | Linear probe macro-F1 on seen vs held-out provider test rows |
| `provider_leakage` | Probe accuracy predicting provider from embedding (lower = better for `h_bio`) |
| `species_from_site` | Species probe accuracy from `h_site` (lower = better) |
| `discovery_curve` | Expert decisions to find each hidden class, clusters- vs windows-ranked |

Baselines (Perch, supervised) get per-deployment mean subtraction as site correction.

---

## 7. Implementation Status

| Module | Status |
|--------|--------|
| `data/annotations.py` | ✅ done |
| `data/windows.py` | ✅ done |
| `data/splits.py` | ✅ done |
| `data/schema.py` | ✅ done |
| `data/datasets.py` | ✅ done (SupervisedDataset + PairDataset simclr/bio/site) |
| `audio/io.py` | ✅ done |
| `audio/bandwidth.py` | ✅ done (zero-phase Butterworth 8 kHz) |
| `audio/features.py` | ✅ done (log-mel / linear / PCEN) |
| `audio/augment.py` | ✅ done (crop, gain, EQ, noise mix, SpecAugment) |
| `eval/embeddings.py` | ✅ done |
| `eval/novelty.py` | ✅ done (kNN distance) |
| `eval/run_eval.py` | ✅ done (novelty AUROC; other metrics NaN until probes/clustering done) |
| `models/tinycnn.py` | ✅ done |
| `models/resnet.py` | ✅ done (timm ResNet18, 1-channel) |
| `models/heads.py` | ✅ done (ProjectionHead + LinearProbe) |
| `losses/ntxent.py` | ✅ done (symmetric NT-Xent) |
| `train/schedules.py` | ✅ done (warmup + cosine, step-level) |
| `train/monitors.py` | ✅ done (knn_monitor, per_dim_std, alignment_uniformity) |
| `train/loop.py` | ✅ done (generic loop, MPS/CUDA/CPU, AMP, checkpointing) |
| `models/biosite.py` | ✅ done (encoder split → h_bio/h_site + two independent ProjectionHeads; dim-mismatch guard) |
| `losses/decorrelation.py` | ✅ done (cross-covariance penalty; unbiased estimator, scale-invariant λ) |
| `eval/clustering.py` | ✅ done (HDBSCAN cluster_candidates + cluster_purity per cluster; purity mapped to hidden classes in run_eval) |
| `eval/probes.py` | ✅ done (species_probe_f1 seen/heldout, provider_leakage 3-fold CV, species_from_site) |
| `eval/discovery.py` | ✅ done (per-class curves keyed by class name; AUC = trapz/N; ValueError on zero hidden) |
| `eval/report.py` | ✅ done (write_results: flatten dict metrics, reject arrays, CSV + markdown append) |
| `eval/run_eval.py` | ✅ fully wired (novelty + clustering + probes + discovery; discovery returns AUC scalars) |
| `models/perch.py` | 🔲 stub (needs JAX/TF on Colab) |
| `windows.parquet` | 🔲 not materialised (needs GCS download run) |

**Test suite: 169 tests, 0 failures.**

### What's needed to get first numbers

1. **Run stage 2** — download audio from GCS, build `windows.parquet` and feature caches (1.6 TB download, the main blocker)
2. **Run Perch baseline on Colab** (stage 3) — JAX/TF has no Apple Metal support; use `notebooks/03_perch_baseline.ipynb`
3. **Train supervised + SimCLR locally on MPS** (stages 4/5) — code is complete and ready to run
4. **Train bio/site model** (stage 7) — `BioSiteModel` + `decorrelation.py` implemented; run `s7_train_biosite.py`
5. **Run `evaluate.py`** on all four embedding sets — the full metrics pipeline is now wired end-to-end
