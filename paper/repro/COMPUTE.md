# Compute log

**Project:** Disentangled SSL for Marine Novelty Detection (FAU DIS)

---

## Hardware used

| Environment | Hardware | Used for |
|---|---|---|
| Local (primary) | Apple M5 Pro, 20-core GPU (MPS), 24 GB unified memory, 668 GB SSD | Stages 1–2, supervised, SimCLR (early runs), BioSite (early runs), all eval |
| RunPod / GCE | NVIDIA A100 or V100 (via RunPod or Google Cloud) | SimCLR ep150 (20261212_185007), BioSite v2 (20261211_233016) |
| Google Colab | NVIDIA T4 (free tier) | Perch baseline (stage 3); JAX/TF no MPS support |

---

## Per-run wall-clock times (approximate)

| Run | Hardware | Epochs | Batch | Wall-clock | GPU-hours |
|---|---|---|---|---|---|
| 20261206_214540_supervised | MPS | 30 | 128 | ~2 h | ~2 h |
| 20261207_022601_simclr | MPS | 100 | 256 | ~10 h | ~10 h |
| 20261209_004450_biosite | MPS | 150 | 64 | ~18 h | ~18 h |
| 20261211_233016_biosite | RunPod (A100) | 150 | 64 | ~4 h | ~4 h |
| 20261212_185007_simclr | RunPod | 150 | 256 | ~3 h | ~3 h |
| Perch baseline | Colab (T4) | N/A | 64 | ~6 h | ~6 h |

---

## Estimated cost for future runs

Prices based on RunPod A100 PCIe at ~$1.00/h (approximate; check current rates).

| Experiment | GPU-hours | Est. cost |
|---|---|---|
| SimCLR retrain (1 seed, bug fixed) | 3 h | ~$3 |
| BioSite retrain + VICReg (1 seed, batch=256) | 5 h | ~$5 |
| BioSite batch=64 comparison (1 seed) | 4 h | ~$4 |
| ×3 seeds for all 3 models | ~36 h | ~$36 |
| Leave-one-provider-out (3 providers × 2 models) | ~30 h | ~$30 |
| **Total estimated (full paper experiments)** | **~75 h** | **~$75** |

---

## Feature caching (stage 2)

Stage 2 (audio download + spectrogram caching) is not counted in GPU-hours above;
it runs on CPU and takes 12–24 h depending on network speed (1.6 TB download).
Pre-cached spectrograms (~50 GB) are not released but can be regenerated from the GCS audio.
