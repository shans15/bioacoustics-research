# Supplementary Material

## Disentangled Self-Supervised Representations for Marine Novelty Detection

**Author:** Sarthak Hans · **Advisor:** Prof. Ali K. Ibrahim  
**Institution:** Florida Atlantic University  
**Last updated:** 2026-12-13

---

**How to read this document.** Sections A, B, and F are complete (non-blocked).
Section C contains all current result files, labelled by what was and was not fixed
at the time of evaluation (not every row is usable as a final result — read the
provenance notes). Sections D and E are stubs pending clean multi-seed experiments
(blocked on C-002, C-003, C-005 bug fixes).

---

## A. Full Dataset Statistics

### A.1 Source dataset

| Field | Value |
|---|---|
| Dataset name | DCLDE 2027 Killer Whale Dataset |
| Data descriptor | Palmer et al., Scientific Data 12(1):1137, 2025 |
| DOI | 10.1038/s41597-025-05281-5 |
| NOAA/NCEI DOI | 10.25921/15ey-mh50 |
| GCS bucket | `gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/` |
| Total annotations (source CSV) | 207,574 bounding-box annotations |
| Providers | 10 |
| Locations | 23 |
| Duration | May 2013 – April 2023 (≈10 years) |
| Total audio | ~1.6 TB |
| Sampling rates | 16 – 256 kHz (varies by provider) |
| Shared bandwidth | 8 kHz (low-pass; set by DFO_CRP maximum usable frequency) |

### A.2 Window construction

| Parameter | Value | Source |
|---|---|---|
| Window length | 5.0 s | `configs/features.yaml` |
| Resampled rate | 32 kHz | `configs/features.yaml` |
| Total windows | 87,291 | `data/processed/windows.parquet` |
| Train windows | 40,171 (46.0%) | parquet |
| Val windows | 8,677 (9.9%) | parquet |
| Test windows | 38,443 (44.1%) | parquet |
| Background windows | 2,000 (all from SIMRES) | parquet |
| Hidden-class windows | 10,231 (all in test, never in train) | parquet |
| Held-out-provider windows | 5,399 (UAF_NGOS; all in test, never in train) | parquet |
| Unique deployments | 861 total (390 train, 84 val, 387 test) | parquet |

**Note on DFO_WDLP:** 84 audio files referenced in Annotations.csv are absent from the
public GCS bucket. This results in 6,381 windows that could not have features cached;
Perch only embedded 70,013 windows for this reason. The window table retains all 87,291
rows; the gap is documented as a known data-access limitation.

### A.3 Per-provider window counts (from frozen window table)

Counts from `data/processed/windows.parquet`. All provider annotations are
bounding-box based; sample rates from `configs/data.yaml`.

| Provider | Total windows | Train | Val | Test | Sample rate (kHz) | Annotation type | Hidden | Heldout |
|---|---|---|---|---|---|---|---|---|
| DFO_CRP | 51,113 | 20,362 | 4,861 | 25,890 | 16 (8 kHz usable) | Detector-driven (weak) | 8,358 | 0 |
| DFO_WDLP | 6,381 | 4,483 | 1,295 | 603 | 32 | Detector-driven (weak) | 18 | 0 |
| JASCO_VFPA | 10,336 | 6,794 | 1,049 | 2,493 | 32 | Detector-driven (weak) | 2 | 0 |
| JASCO_VFPA_ONC | 1,459 | 1,005 | 148 | 306 | 48 | Detector-driven (weak) | 39 | 0 |
| ONC | 1,686 | 362 | 137 | 1,187 | 128 | Detector-driven (weak) | 955 | 0 |
| OrcaSound | 1,961 | 1,726 | 16 | 219 | 44.1 | Detector-driven (weak) | 0 | 0 |
| SIMRES | 5,076 | 3,794 | 652 | 630 | 96 | Exhaustive (strong) | 0 | 0 |
| SIO | 2,684 | 1,645 | 519 | 520 | 48 | Detector-driven (weak) | 316 | 0 |
| SMRUConsulting | 1,196 | 0 | 0 | 1,196 | 256 | Detector-driven (weak) | 84 | 0 |
| UAF_NGOS | 5,399 | 0 | 0 | 5,399 | 48 | Detector-driven (weak) | 459 | 5,399 |
| **Total** | **87,291** | **40,171** | **8,677** | **38,443** | — | — | **10,231** | **5,399** |

### A.4 Class distribution (all 87,291 windows)

| Label | Windows | Is hidden | Description |
|---|---|---|---|
| HW | 25,000 | No | Humpback whale |
| KW_SRKW | 14,871 | No | Southern Resident killer whale |
| AB | 10,872 | No | Ambient/background biological |
| KW_TKW | 9,480 | No | Bigg's (Transient) killer whale |
| UndBio | 8,300 | **Yes (far-OOD)** | Undetermined biological sound |
| KW_NRKW | 5,601 | No | Northern Resident killer whale |
| KW | 5,296 | No | Killer whale (ecotype unspecified) |
| KW_SAR | 3,940 | No | Southern Alaska Resident killer whale |
| background | 2,000 | No | True background (SIMRES only) |
| KW_OKW | 1,931 | **Yes (near-OOD)** | Offshore killer whale |

**Annotation strength:** 5,076 windows (5.8%) are `strong` (from SIMRES exhaustive
annotation); 82,215 (94.2%) are `weak` (detector-driven). Background windows come
exclusively from SIMRES.

---

## B. Hyperparameter Tables

### B.1 Feature extraction

| Parameter | Value | Source |
|---|---|---|
| Input sample rate | 32,000 Hz | `configs/features.yaml:sample_rate` |
| Window length | 5.0 s (160,000 samples) | `configs/features.yaml:window_length_s` |
| Spectrogram type | Log-mel | `configs/features.yaml:spectrogram.kind` |
| FFT size (n_fft) | 1,024 | `configs/features.yaml:spectrogram.n_fft` |
| Hop length | 320 (10 ms, 5× resampling decimation factor) | `configs/features.yaml:spectrogram.hop_length` |
| Mel bins | 128 | `configs/features.yaml:spectrogram.n_mels` |
| Frequency range | 0 – 8,000 Hz | `configs/features.yaml:spectrogram.f_min/f_max` |
| Output shape | 128 × 500 (mel × time) | Computed from above |

### B.2 Encoder architecture

| Component | Description | Value |
|---|---|---|
| Backbone | ResNet18 | `configs/model/resnet18.yaml:timm_model` |
| Pretrained | No | `configs/model/resnet18.yaml:pretrained: false` |
| Input channels | 1 (single-channel spectrogram) | `configs/model/resnet18.yaml:in_channels` |
| Embedding dimension (shared) | 512 | `configs/model/resnet18.yaml:embedding_dim` |
| Total parameters (backbone) | 11,170,240 | Computed (timm resnet18, num_classes=0) |
| h_bio dimension | 256 | `configs/train/biosite.yaml:split.bio_dim` |
| h_site dimension | 256 | `configs/train/biosite.yaml:split.site_dim` |
| Projector (all models) | Linear 512→512 (ReLU) → Linear 512→128 | `configs/train/simclr.yaml:projector` |

### B.3 Training hyperparameters

All values confirmed from resolved configs where available; yaml template otherwise.
⚠ = deviates from current yaml template; actual training value shown.

| Hyperparameter | Supervised | SimCLR | BioSite v1 |
|---|---|---|---|
| Epochs | 30 | 150 | 150 |
| Batch size | 128 | 256 | 64 |
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 3×10⁻⁴ | 1×10⁻³ | 1×10⁻³ |
| Weight decay | 1×10⁻⁴ | 1×10⁻⁶ | 1×10⁻⁶ |
| LR scheduler | Cosine | Cosine | Cosine |
| Warmup epochs | 2 | 5 | 5 |
| AMP (mixed precision) | Yes | No | No |
| NT-Xent temperature | N/A | 0.5 | ⚠ 0.2 (yaml: 0.5) |
| Loss weight (bio head) | N/A | N/A | 1.0 |
| Loss weight (site head) | N/A | N/A | 1.0 |
| Decorrelation | N/A | N/A | Disabled |
| VICReg variance weight | N/A | N/A | None (not in codebase at time of training) |
| Seed | 0 | 0 | 0 |
| Hardware | MPS (M5 Pro) | RunPod A100 | MPS (M5 Pro) |

**Source files:** Supervised: `configs/train/supervised.yaml`. SimCLR:
`configs/train/simclr.yaml` + `outputs/runs/20261212_185007_simclr/config.resolved.yaml`.
BioSite v1: `outputs/runs/20261209_004450_biosite/config.resolved.yaml` (temperature
deviation confirmed here — yaml template had 0.5 but training ran at 0.2).

### B.4 Augmentation parameters

| Augmentation | Supervised | SimCLR | BioSite |
|---|---|---|---|
| Time crop | Yes | Yes | Yes |
| Per-bin gain (±dB) | 6.0 | 12.0 | 12.0 |
| EQ tilt (±dB) | No | 12.0 | 12.0 |
| SpecAugment time masks | 2 | 2 | 2 |
| SpecAugment freq masks | 1 | 1 | 1 |
| Foreign noise mix | No | No | No (flag=true in resolved config but INERT: training uses pre-cached spectrograms, not waveforms) |

**Note:** Per-bin gain (applied in log-mel space, one gain value per mel bin) partially
survives ResNet BatchNorm; global scalar gain is cancelled entirely by BN and was
replaced with per-bin gain at commit 4a20c8f. The effective channel augmentation is
per-bin gain + EQ tilt + SpecAugment.

### B.5 Evaluation hyperparameters

From `configs/eval.yaml`:

| Parameter | Value |
|---|---|
| kNN k | 20 |
| Bootstrap samples | 1,000 |
| Bootstrap seed | 42 |
| HDBSCAN min_cluster_size | 50 |
| HDBSCAN min_samples | 5 |
| Site correction (baselines) | Per-deployment mean subtraction |
| Probe: max iterations | 1,000 |
| Probe: solver | lbfgs |

---

## C. Result File Index

> **Warning:** Not all result files below represent valid final results.
> Read provenance notes carefully. Use STATE.md §4 for the current best-row summary.
> Do NOT use `outputs/results/summary.md` — it has misaligned columns (C-001).

For each file, the eval-bug status indicates which known issues affected the result:
- **C-002**: OOD contamination in negative set (held-out-provider rows in negatives) — inflates AUROC
- **C-003**: SimCLR epoch seed never updated — training with fixed augmentations
- **C-005**: h_bio collapse (255/256 dims near-zero)

| Result CSV | Embedding | Checkpoint | Eval code | C-002 fixed | C-003 fixed | C-005 applies | Notes |
|---|---|---|---|---|---|---|---|
| `perch.csv` | `perch.npz` | Perch v2 TF Hub | pre-fix | No | N/A | N/A | Likely inflated AUROC |
| `supervised_stage4.csv` | `supervised_stage4.npz` | 20261206_214540 / best.pt | pre-fix | No | N/A | N/A | Likely inflated |
| `supervised_v2.csv` | `supervised_stage4.npz` | same | post-fix | Yes | N/A | N/A | Best supervised result |
| `simclr_stage5.csv` | `simclr_stage5.npz` | 20261207_022601 / best.pt | pre-fix | No | Yes (C-003 bug present) | N/A | Superseded |
| `simclr_ep150.csv` | `simclr_ep150.npz` | 20261212_185007 / best.pt | post-fix | Yes | Yes (C-003 bug present) | N/A | Best SimCLR; C-003 inflates result |
| `biosite_ep25_bio.csv` | `biosite_ep25_bio.npz` | 20261209_004450 / best.pt | pre-fix | No | N/A | Yes | Superseded |
| `biosite_bio_ep150.csv` | `biosite_bio.npz` | 20261209_004450 / best.pt | post-fix | Yes | N/A | Yes | Best.pt with strict=False fix |
| `biosite_ep150_bio.csv` | `biosite_ep150_bio.npz` | 20261209_004450 / last.pt | pre-fix | No | N/A | Yes | Last.pt; C-002 inflates |
| `biosite_ep150_bio_fixed.csv` | same | same | post-fix (partial) | Partial | N/A | Yes | FPR and species_from_site added |
| `biosite_v2_bio.csv` | `biosite_v2_bio.npz` | 20261211_233016 / last.pt | post-fix | Yes | N/A | Yes | v2 (RunPod); below-0.5 — see C-006 |
| `biosite_v2_site.csv` | `biosite_v2_site.npz` | same | post-fix | Yes | N/A | Yes | v2 site head |

**Recommendation:** For any comparison, use only `supervised_v2.csv`, `simclr_ep150.csv`,
and `biosite_bio_ep150.csv` as a provisional set — all three have C-002 handled in code
(though simclr_ep150 and biosite rows are still tainted by C-003 and C-005 respectively).
No result should be reported as final until C-002, C-003, and C-005 are fixed and
experiments rerun.

---

## D. Per-Provider F1 Breakdown   ⛔ STUB

**Blocked on clean experiment results (C-002, C-003, C-005 bug fixes + retrain).**

This section will report `heldout_provider_f1` broken out per species and per provider,
comparing how each model generalises to the UAF_NGOS held-out provider versus
seen-provider test windows.

Placeholder row structure (to be filled after Phase 13):

| Model | HW seen-F1 | KW_SRKW seen-F1 | KW_TKW seen-F1 | … | UAF_NGOS overall F1 |
|---|---|---|---|---|---|
| Supervised | TBD | TBD | TBD | … | TBD |
| SimCLR | TBD | TBD | TBD | … | TBD |
| BioSite h_bio | TBD | TBD | TBD | … | TBD |

---

## E. Ablation Results   ⛔ STUB

**Blocked on clean experiment results.**

Planned ablations (see EXPERIMENTS_TODO.md, Phase 4):
- Batch size: BioSite at 256 (matching SimCLR) vs 64
- Temperature: τ=0.2 (v1 actual) vs τ=0.5 (current yaml)
- Decorrelation penalty on vs off
- VICReg variance term on vs off (C-005 fix)
- 8 kHz vs 12 kHz bandwidth (dropping DFO_CRP)
- With vs without per-deployment mean subtraction for baselines

---

## F. Compute Log

Hardware and wall-clock times from `paper/repro/COMPUTE.md`.

### F.1 Hardware

| Environment | Hardware | Used for |
|---|---|---|
| Local (primary) | Apple M5 Pro, 20-core GPU (MPS), 24 GB unified memory | Stages 1–2, supervised, early SimCLR/BioSite runs, all eval |
| RunPod / GCE | NVIDIA A100 (RunPod, ~$1/h) | SimCLR ep150, BioSite v2 |
| Google Colab | NVIDIA T4 | Perch baseline (JAX/TF, no stable MPS support) |

### F.2 Per-run wall-clock times

| Run dir | Model | Hardware | Epochs | Batch | Wall-clock | GPU-hours |
|---|---|---|---|---|---|---|
| 20261206_214540_supervised | Supervised | MPS | 30 | 128 | ~2 h | ~2 h |
| 20261207_022601_simclr | SimCLR | MPS | 100 | 256 | ~10 h | ~10 h |
| 20261209_004450_biosite | BioSite v1 | MPS | 150 | 64 | ~18 h | ~18 h |
| 20261211_233016_biosite | BioSite v2 | RunPod A100 | 150 | 64 | ~4 h | ~4 h |
| 20261212_185007_simclr | SimCLR ep150 | RunPod | 150 | 256 | ~3 h | ~3 h |
| Perch baseline | Perch | Colab T4 | N/A | 64 | ~6 h | ~6 h |

### F.3 Estimated cost for future experiments

Based on RunPod A100 PCIe at ~$1.00/h (approximate; verify current rates).

| Experiment | GPU-hours | Estimated cost |
|---|---|---|
| SimCLR retrain (bug-fixed, 1 seed) | 3 h | ~$3 |
| BioSite retrain + VICReg (1 seed, batch=256) | 5 h | ~$5 |
| BioSite batch=64 comparison (1 seed) | 4 h | ~$4 |
| ×3 seeds for all 3 SSL models | ~36 h | ~$36 |
| Leave-one-provider-out (3 providers × 2 models) | ~30 h | ~$30 |
| **Total (full paper experiments)** | **~75 h** | **~$75** |

Feature caching (stage 2: audio download + spectrogram caching) is not counted above;
it runs on CPU and takes 12–24 h depending on network speed and requires ~1.6 TB
temporary disk. Pre-cached spectrograms (~50 GB) can be regenerated from the GCS audio
using `python scripts/s2_cache_features.py`.
