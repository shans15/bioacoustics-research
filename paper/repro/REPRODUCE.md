# Reproducibility Instructions

**Project:** Disentangled SSL for Marine Novelty Detection (FAU DIS)
**Last updated:** 2026-12-12

This document describes how to reproduce every result in the paper from scratch.
Read `SEEDS.md` and `COMPUTE.md` in this directory for seed and hardware details.

---

## 1. Environment

**Python version:** 3.11 (required; 3.10 works with minor adjustments).

```bash
git clone <repo-url> dis-bioacoustics
cd dis-bioacoustics
git checkout paper        # paper branch has all fixes

python3.11 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"   # installs all deps from pyproject.toml
cp .env.example .env
# Edit .env: set DIS_DATA_ROOT=./data  (or /content/drive/MyDrive/dis/data on Colab)
```

Verify:
```bash
make test                 # 169 tests; all should pass
```

---

## 2. Data access

The DCLDE 2027 dataset is publicly available via GCS (anonymous access, no credentials needed).

```
gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/
```

DOI: 10.25921/15ey-mh50
Dataset paper: Palmer et al., Scientific Data, 2025. https://www.nature.com/articles/s41597-025-05281-5

**Known gap:** 84 audio files from provider DFO_WDLP are absent from the public GCS bucket
(the annotation CSV references them but the objects do not exist). The pipeline handles this
gracefully — those windows are skipped during feature caching. This affects 6,381 / 87,291
windows (7.3%). Results reported in the paper exclude these windows.

---

## 3. Stage 1 — Fetch and explore annotations

```bash
make stage1
# or manually:
python scripts/s1_fetch_annotations.py
python scripts/s1_explore.py
```

Output: `data/meta/Annotations.csv` (207,574 rows), exploration figures in `outputs/figures/s1_*/`.
This stage reads from GCS anonymously; no audio is downloaded.

The resolved data config (`configs/data.yaml`) is already populated with:
- 10 providers (DFO_CRP, DFO_WDLP, JASCO_VFPA, JASCO_VFPA_ONC, ONC, OrcaSound,
  SIMRES, SIO, SMRUConsulting, UAF_NGOS)
- Hidden classes: `KW_OKW` (near), `UndBio` (far)
- Held-out provider: `UAF_NGOS`
- Shared bandwidth: 8 kHz
- Strong provider (background source): `SIMRES` only

---

## 4. Stage 2 — Build windows and feature caches

**Warning: this stage downloads ~1.6 TB of audio. Requires significant disk space and time.**

```bash
# Select and download audio (slow — ~12 hours on a fast connection)
python scripts/s2_select_and_download.py

# Build the frozen window table (fast)
python scripts/s2_build_windows.py

# Cache spectrograms and waveforms (several hours on CPU; faster on GPU)
python scripts/s2_cache_features.py
```

Output:
- `data/processed/windows.parquet` — 87,291 windows (40,171 train / 8,677 val / 38,443 test)
- `data/features/spectrograms/` — sharded .npz, log-mel 128 × ~500
- `data/features/waveforms/` — sharded .npz, 32 kHz mono float32, 5 s

The window table is frozen after this step and never modified. It is released as a
standalone artifact (see §9 below) so stages 3–7 can be reproduced without re-downloading audio.

Verify: `python -c "from dislib.data.schema import validate; validate()"`

---

## 5. Stage 3 — Perch 2.0 baseline

**Note: Perch 2.0 requires JAX/TensorFlow. There is no stable Apple Metal (MPS) support.**
Run this stage on Colab or a Linux machine with CUDA.

```bash
# On Colab: open notebooks/03_perch_baseline.ipynb
# On a Linux GPU machine:
python scripts/s3_embed_perch.py --output data/embeddings/perch.npz
python scripts/evaluate.py --embeddings data/embeddings/perch.npz --output outputs/results/perch.csv
```

The Perch model is loaded from TF Hub: `google/bird-vocalization-classifier/tensorFlow2/perch_v2/1`
(no credentials needed; public Hub model).

---

## 6. Stage 4 — Supervised baseline

```bash
python scripts/s4_train_supervised.py --config configs/train/supervised.yaml
# Checkpoint saved to: outputs/runs/<timestamp>_supervised/

# Embed
python scripts/embed.py \
  --checkpoint outputs/runs/<timestamp>_supervised/best.pt \
  --model-type supervised \
  --output data/embeddings/supervised.npz

# Evaluate
python scripts/evaluate.py \
  --embeddings data/embeddings/supervised.npz \
  --output outputs/results/supervised.csv
```

Expected: near-AUROC ≈ 0.63, macro-F1 on seen test rows > 0.70 (sanity check).
Hardware: Apple M5 Pro MPS, ~2 hours for 30 epochs.

---

## 7. Stage 5 — SimCLR baseline

**Bug fixed:** `s5_train_simclr.py` must call `train_ds.set_epoch(epoch)` after
`train_sampler.set_epoch(epoch)` (commit after C-003 fix). Confirm this is applied before training.

```bash
python scripts/s5_train_simclr.py --config configs/train/simclr.yaml
# Checkpoint: outputs/runs/<timestamp>_simclr/best.pt and last.pt

python scripts/embed.py \
  --checkpoint outputs/runs/<timestamp>_simclr/best.pt \
  --model-type simclr \
  --output data/embeddings/simclr.npz

python scripts/evaluate.py \
  --embeddings data/embeddings/simclr.npz \
  --output outputs/results/simclr.csv
```

Config: batch=256, temp=0.5, 150 epochs, seed=0, AdamW, cosine LR.
Hardware: local MPS ~12 h; RunPod A100 ~3 h.

---

## 8. Stage 7 — Bio/site encoder

**Bug to fix first (C-005):** add VICReg variance term to `s7_train_biosite.py` to prevent
h_bio collapse before running this stage.

```bash
python scripts/s7_train_biosite.py --config configs/train/biosite.yaml
# Checkpoint: outputs/runs/<timestamp>_biosite/best.pt and last.pt

# Embed both heads
python scripts/embed.py \
  --checkpoint outputs/runs/<timestamp>_biosite/last.pt \
  --model-type biosite --head bio \
  --output data/embeddings/biosite_bio.npz

python scripts/embed.py \
  --checkpoint outputs/runs/<timestamp>_biosite/last.pt \
  --model-type biosite --head site \
  --output data/embeddings/biosite_site.npz

# Evaluate each head
python scripts/evaluate.py \
  --embeddings data/embeddings/biosite_bio.npz \
  --output outputs/results/biosite_bio.csv

python scripts/evaluate.py \
  --embeddings data/embeddings/biosite_site.npz \
  --output outputs/results/biosite_site.csv
```

Config: batch=64 (local MPS) or 256 (GPU), temp=0.5, 150 epochs, seed=0.

**Bug fix required before evaluation (C-002):** in `src/dislib/eval/run_eval.py`,
the novelty negative mask must be:
```python
neg_mask = ~is_hidden & ~is_heldout_provider   # correct
# NOT: neg_mask = ~is_hidden                   # wrong — inflates AUROC
```

---

## 9. Released artifacts

The following are released to allow reproducing evaluation without re-downloading audio:

| Artifact | Location | Contents |
|---|---|---|
| Window table | `data/processed/windows.parquet` | 87,291 window metadata rows; no audio |
| Configs | `configs/` | All YAML configs, committed to git |
| Splits | Encoded in windows.parquet | Deployment-grouped train/val/test |

**Not released** (too large or proprietary):
- Raw audio (1.6 TB) — available from GCS as above
- Pre-cached spectrograms (~50 GB) — regenerate from audio with stage 2

---

## 10. Canonical evaluation

Once all embeddings exist, produce `paper/results/canonical.csv`:

```bash
python paper/scripts/build_results_table.py
```

This re-runs `evaluate.py` on every embedding in `data/embeddings/` and records
provenance (run dir, config hash, commit, date) for each row.
