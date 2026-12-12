# STATE.md — Phase 0 snapshot (2026-12-12)

This file records what exists in the repo right now: pipeline status, trained
checkpoints, result file provenance, method deviations, and repo hygiene issues.
It is a point-in-time snapshot; update when a new run supersedes an entry.

**Do not read numbers from `outputs/results/summary.md`** — it has misaligned
columns and duplicate rows (see C-001 in CALLOUTS.md). Use the per-model CSVs
in `outputs/results/` instead.

---

## 1. Pipeline stages

| Stage | Status | Notes |
|---|---|---|
| 1 Explore | Done | `configs/data.yaml` populated; 10 providers, hidden = KW_OKW + UndBio, heldout = UAF_NGOS, shared bandwidth = 8 kHz |
| 2 Windows | Done | `data/processed/windows.parquet` exists; `schema.validate()` passes; 70,013 windows |
| 3 Perch baseline | Done | Ran on Colab (Kaggle kernel); git commit recorded as `unknown` in embedding meta |
| 4 Supervised | Done | checkpoint in `outputs/runs/20261206_214540_supervised/`; sanity-check passed |
| 5 SimCLR | Done (multiple runs) | Best run: `outputs/runs/20261212_185007_simclr/`; see §2 for full list |
| 6 Validate | Not done | No gate script; not on the critical path for the paper |
| 7 Bio/site | Partial | Two complete runs; results weaker than SimCLR; several eval bugs found — see CALLOUTS.md |

---

## 2. Trained checkpoints

Each entry gives the run directory, the git commit the code was at when training ran,
and the config settings that most affect comparability.

### Supervised

| Run dir | Commit | Epochs | Batch | Seed | Notes |
|---|---|---|---|---|---|
| `20261206_181047_supervised` | c1cb16d | 30 | 128 | 0 | Early run, no last.pt |
| `20261206_210233_supervised` | ba0648e | 30 | 128 | 0 | Has best.pt only |
| **`20261206_214540_supervised`** | ba0648e | 30 | 128 | 0 | **Canonical.** Has best.pt + last.pt; `supervised_stage4.npz` from this run |

### SimCLR

All runs: ResNet18, emb_dim=512, projector 512→128, seed=0.

| Run dir | Commit | Epochs | Batch | Temp | Checkpoints | Notes |
|---|---|---|---|---|---|---|
| `20261207_000657_simclr` | e46e7da | 100 | 256 | 0.2 | best.pt | Old temp; superseded |
| `20261207_022601_simclr` | 56849ef | 100 | 256 | 0.2 | best.pt, last.pt partial | Old temp; `simclr_stage5.npz` from this run |
| `20261212_005235_simclr` | — | — | — | — | none | No checkpoint saved; run failed or was aborted |
| `20261212_010042_simclr` | — | — | — | — | none | No checkpoint saved |
| `20261212_011259_simclr` | — | — | — | — | none | No checkpoint saved |
| `20261212_081400_simclr` | — | — | — | — | .gstmp only | In-progress or interrupted |
| `20261212_125505_simclr` | — | — | — | — | none | No checkpoint saved |
| `20261212_183649_simclr` | — | — | — | — | none | No checkpoint saved |
| **`20261212_185007_simclr`** | 69099ed | 150 | 256 | 0.5 | best.pt | **Canonical.** `simclr_ep150.npz` from this run |
| `outputs/runs/simclr_ep150/` | — | — | — | — | nested dirs | Index of earlier simclr runs; not a run dir itself |

**Note:** The jump from ep100 runs (temp=0.2) to the canonical ep150 run (temp=0.5) reflects
a deliberate temperature change to match biosite.yaml for a fair comparison. Many intermediate
runs have no saved checkpoints — they were likely aborted early.

### BioSite

All runs: ResNet18, emb_dim=512, split 256+256, projector 512→128, temp=0.5, decorrelation=false, seed=0.

| Run dir | Commit | Epochs | Batch | Checkpoints | Notes |
|---|---|---|---|---|---|
| `20261208_175251_biosite` | 56849ef | 1 | 64 | best.pt, last.pt | Test/smoke run; 1 epoch only |
| `20261208_180556_biosite` | 56849ef | — | 64 | best.pt | Short run; superseded |
| **`20261209_004450_biosite`** | 56849ef | 150 | 64 | best.pt (~ep 25), last.pt (ep 150) | **Canonical v1.** Multiple embeddings extracted |
| **`20261211_233016_biosite`** | aad979c | 150 | 64 | best.pt, last.pt | **v2 (RunPod).** Results substantially worse — see C-006 |

---

## 3. Embedding files and result provenance

| Embedding file | Checkpoint | Embed commit | Result CSV(s) |
|---|---|---|---|
| `supervised_stage4.npz` | 20261206_214540 / best.pt | e82fd3f | `supervised_stage4.csv`, `supervised_v2.csv` |
| `simclr_stage5.npz` | 20261207_022601 / best.pt (ep~100) | 56849ef | `simclr_stage5.csv`, `simclr_ep60.csv` |
| `simclr_ep150.npz` | 20261212_185007 / best.pt (ep~150) | 69099ed | `simclr_ep150.csv` |
| `biosite_ep25_bio.npz` | 20261209_004450 / best.pt | 56849ef | `biosite_ep25_bio.csv`, `biosite_ep25_bio_fixed.csv` |
| `biosite_ep25_site.npz` | 20261209_004450 / best.pt | 56849ef | `biosite_ep25_site.csv` |
| `biosite_bio.npz` | 20261209_004450 / best.pt | 4d73d61 (strict=False fix) | `biosite_bio_ep150.csv` |
| `biosite_site.npz` | 20261209_004450 / best.pt | 4d73d61 | `biosite_site_ep150.csv` |
| `biosite_ep150_bio.npz` | 20261209_004450 / last.pt | 56849ef | `biosite_ep150_bio.csv`, `biosite_ep150_bio_fixed.csv` |
| `biosite_ep150_site.npz` | 20261209_004450 / last.pt | 56849ef | `biosite_ep150_site.csv`, `biosite_ep150_site_fixed.csv` |
| `biosite_v2_bio.npz` | 20261211_233016 / last.pt | 37ec2d8 | `biosite_v2_bio.csv` |
| `biosite_v2_site.npz` | 20261211_233016 / last.pt | 37ec2d8 | `biosite_v2_site.csv` |
| `perch.npz` | Perch v2 / TF Hub | unknown | `perch.csv` |

### Naming confusion

- `biosite_ep25_*` = from **best.pt** of the 150-epoch v1 run (early stopping at ~ep 25); named for epoch not checkpoint type.
- `biosite_ep150_*` = from **last.pt** of the same run (epoch 150).
- `biosite_bio_ep150.csv` / `biosite_site_ep150.csv` = from `biosite_bio.npz` / `biosite_site.npz`, which are **best.pt** re-embedded with strict=False fix (commit 4d73d61). Same checkpoint as ep25; different embed code.
- `*_fixed.csv` = same embedding as the unfixed counterpart, re-evaluated with updated eval code (adds fpr_at_95tpr and species_from_site). The AUROC changed between fixed and unfixed evals because the site_correction was applied differently.

---

## 4. Best current results (per-model, highest near-AUROC)

All numbers from individual CSVs; `summary.md` not used.

| Model | near-AUROC | far-AUROC | FPR@95TPR | provider_leakage | Source CSV |
|---|---|---|---|---|---|
| supervised (stage4 eval) | 0.6628 | 0.5390 | — | 0.977 | supervised_stage4.csv |
| supervised (re-eval v2) | 0.6285 | 0.4828 | 0.942 | 0.977 | supervised_v2.csv |
| simclr ep150 | 0.6370 | 0.5469 | 0.865 | 0.798 | simclr_ep150.csv |
| simclr ep100 (stage5) | 0.5853 | 0.4749 | — | 0.919 | simclr_stage5.csv |
| perch | 0.5556 | 0.6269 | 0.823 | 0.710 | perch.csv |
| biosite v1 h_bio (last.pt) | 0.5643 | 0.5772 | — | 0.724 | biosite_ep150_bio.csv |
| biosite v1 h_bio (best.pt) | 0.5089 | 0.5229 | 0.917 | 0.724 | biosite_bio_ep150.csv |
| biosite v1 h_site (last.pt) | 0.5876 | 0.5873 | — | 0.951 | biosite_ep150_site.csv |
| biosite v1 h_site (best.pt) | 0.5335 | 0.5323 | 0.912 | 0.951 | biosite_site_ep150.csv |
| biosite v2 h_bio (last.pt) | 0.4328 | 0.4806 | 0.955 | 0.555 | biosite_v2_bio.csv |
| biosite v2 h_site (last.pt) | 0.4056 | 0.4340 | 0.968 | 0.555 | biosite_v2_site.csv |

**Key observations:**
1. Bio/site h_bio does not currently beat SimCLR (0.564 vs 0.637) or supervised (0.663/0.628).
2. h_site leakage is 0.95 — the site head carries strong provider identity, as expected by design.
3. h_bio leakage (0.724) is lower than h_site (0.951) but still high; adjusted leakage ≈ 38% above chance (DFO_CRP majority class ≈ 55.5% of test rows).
4. Perch has the best far-AUROC (0.627) and worst near-AUROC (0.556); strong on UndBio, weak on KW_OKW.
5. All AUROCs and eval metrics are **inflated** by an OOD contamination bug in the negative set (C-002); true values will be lower after the fix.
6. All results come from a single seed (seed=0); no cross-seed CIs exist yet (C-009).

---

## 5. Method deviations (from `docs/paper-notes.md`)

These are deviations from the stated method in CLAUDE.md §1. They must be disclosed
accurately in the paper.

### a. Gain augmentation — fixed but weaker than spec
Scalar ±12 dB gain on a log-mel spectrogram is a DC offset cancelled by the ResNet's
input BatchNorm. The fix (commit 4a20c8f) replaced it with per-mel-bin gain, which
partially survives BatchNorm. Effective channel model: per-bin gain + EQ tilt + SpecAugment.
The spec also called for waveform-domain amplitude variation; this is a limitation.

### b. Foreign-noise mix disabled
`foreign_noise_mix: false` in both `simclr.yaml` and `biosite.yaml`. Noise mixing
requires waveform-domain access but training uses pre-cached spectrograms. Both models
are equally affected; the internal comparison is fair, but the implemented channel model
diverges from CDPAM and from the spec.

### c. Batch-size asymmetry
SimCLR `batch_size: 256`; BioSite `batch_size: 64`. NT-Xent quality scales with number
of negatives (SimCLR has 510 per anchor; BioSite has 126). This gives SimCLR a structural
advantage in contrastive efficiency. Motivated by MPS memory on the local machine; a
fair comparison requires running BioSite at batch=256 on a GPU with sufficient VRAM.

### d. Checkpoint selection by val NT-Xent loss
`best.pt` is the checkpoint with the lowest validation NT-Xent loss on augmented pairs.
This is dominated by batch composition and augmentation randomness, not representation
quality. `last.pt` (epoch 150) often gives higher novelty AUROC than `best.pt`.

### e. Temperature change between SimCLR runs
Early SimCLR runs used `temperature: 0.2` (commits up to ~56849ef); the canonical
ep150 run uses `temperature: 0.5` to match BioSite. Results from the 0.2-temperature
runs (simclr_stage5.csv, simclr_ep60.csv) are not directly comparable.

---

## 6. Repo hygiene issues

- **11 modified unstaged files** on main/paper branch: `configs/cv/grounding_dino.yaml`,
  `configs/train/biosite.yaml`, `configs/train/simclr.yaml`, `scripts/runpod_entry.sh`,
  `scripts/runpod_v2.py`, `scripts/s3_embed_perch.py`, `scripts/s5_train_simclr.py`,
  `src/dislib/models/perch.py`, `src/whaledet/data/raven.py`,
  `src/whaledet/models/grounding_dino.py`, `src/whaledet/train/finetune.py`.
  These should be committed or stashed before any new run.
- **Large untracked binaries** in repo root: `rtdetr-l.pt` (66 MB), `yolov8n.pt`.
  Not in `.gitignore`; risk of accidental commit.
- **`README.md` stale**: still says "Scaffold only" at lines 46–48.
- **Branch 10 commits ahead of origin/main**; not pushed.
- **`outputs/runs/simclr_ep150/`** and **`simclr_ep150_runpod/`** are run-index
  directories (contain subdirectory pointers), not individual run dirs. The actual
  canonical run is `outputs/runs/20261212_185007_simclr/`.
- **`.gstmp` files** in some run dirs (`best_epoch59.pt_.gstmp`,
  `simclr_epoch59.pt_.gstmp`) are GCS partial uploads, not valid checkpoints.

---

## 7. What needs to happen before the paper can claim any result

In priority order (see CALLOUTS.md for full details):

1. Fix `run_eval.py` neg_mask OOD contamination (C-002) and re-run eval on all embeddings.
2. Fix `s5_train_simclr.py` epoch seed (C-003) and retrain SimCLR from scratch.
3. Wire `species_from_site` in `run_eval.py` (C-004).
4. Fix cluster_purity to hidden-only windows (C-012).
5. Address h_bio collapse with VICReg variance term (C-005).
6. After above fixes: re-run with ≥3 seeds (C-009) and batch=256 BioSite (C-008).
7. Decide framing once clean results are in (Phase 3).
