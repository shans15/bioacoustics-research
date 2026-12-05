# CLAUDE.md — Disentangled SSL for Marine Novelty Detection (FAU DIS)

This file is the project spec. Read it fully before creating or changing anything.

## 1. What this project is

**Research question.** Does a self-supervised encoder trained to separate *what made a sound* (biology) from *how it was recorded* (site, hydrophone, gain) detect **unknown** marine sounds, and hold up at **unseen sites**, better than (a) Google's Perch 2.0 and (b) a plain single-embedding SimCLR encoder?

**Why it matters.** Passive acoustic monitoring produces far more audio than experts can review. Classifiers miss novel sounds. Existing marine SSL work (PAM-SimCLR, Acs, Ibrahim, Zhuang & Chérubin, PLOS Comp Bio 2026) does not model recorder/site effects, does not compare against Perch, and does not test unknown-class detection. This project fills those gaps.

**Core idea.** Borrowed from CDPAM (Manocha et al., 2021): one shared encoder whose output is split into two embeddings, each trained with a different contrastive positive-pair rule:

| Head   | Positive pair                                                                 | Learns                 |
|--------|-------------------------------------------------------------------------------|------------------------|
| h_bio  | Same event, two *independent* channel augmentations (EQ, gain, foreign noise, time crop) | What made the sound    |
| h_site | Two *different* events sharing a channel (same deployment, or same synthetic EQ+noise applied to both) | How it was recorded    |

**Dataset.** DCLDE 2027 killer whale dataset (NOAA NCEI, DOI 10.25921/15ey-mh50). Public GCS bucket:
`gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/`
~225k bounding-box annotations, 1.6 TB audio, 11 providers, 23 locations, 16–256 kHz sample rates. Classes: Resident / Bigg's (Transient) / Offshore killer whales, humpback, Pacific white-sided dolphin, echolocation clicks, ship noise, background, unknown biological.

**The owner is building this to learn.** See section 9: scaffold with typed stubs, docstrings and tests. Do NOT implement model, loss, or evaluation logic unless explicitly asked.

## 2. Design principles (non-negotiable)

1. **One frozen window table.** `data/processed/windows.parquet` defines every example, its label and its split. It is created once in stage 2 and never edited afterwards. Every model is evaluated on exactly these rows.
2. **One evaluation entry point.** `src/dis/eval/run_eval.py` takes *any* embeddings file whose rows align with the window table and returns the full metrics table. Every encoder (Perch, SimCLR, bio/site) goes through the same code.
3. **Hidden classes and the held-out provider never touch training.** Enforced in code (assertions in the data loaders), not by convention.
4. **Splits are grouped by deployment** (never random by window) — neighbouring windows are near-duplicates.
5. **Config over constants.** All paths, sample rates, window lengths, class lists and hyperparameters live in `configs/*.yaml`. No magic numbers in `src/`.
6. **Raw audio is transient.** Download → process into windows → save processed arrays → delete raw audio. Only processed outputs persist.
7. **Runs are reproducible.** Seed everything; every training/eval run writes its resolved config + git commit hash next to its outputs.

## 3. Compute and storage environments

The same code must run in two places:

| Where | Used for | Storage |
|---|---|---|
| Local (VS Code, CPU) | Stage 1 (CSV exploration), unit tests, small debugging | `./data/` in the repo (git-ignored) |
| Colab GPU (via the Google Colab VS Code extension or the web UI) | Stages 2–7 | Colab temp disk for raw audio; Google Drive for persistent outputs |
| Kaggle (optional, later) | Long training runs | Kaggle datasets / outputs |

Implement path resolution in `src/dis/paths.py`: a single `get_paths()` that reads `DIS_DATA_ROOT` from the environment (default `./data`). On Colab, the notebook sets `DIS_DATA_ROOT=/content/drive/MyDrive/dis/data`. Nothing else in the code hardcodes a path.

GCS access must be **anonymous** (`storage.Client.create_anonymous_client()`); no credentials in the repo.

## 4. Repository layout

Create exactly this structure:

```
dis-bioacoustics/
├── CLAUDE.md                  # this file
├── README.md                  # short: question, setup, how to run each stage
├── pyproject.toml             # package "dis", src layout, deps (section 5)
├── .gitignore                 # data/, outputs/, .venv/, __pycache__/, *.npy, *.npz, *.parquet, .ipynb_checkpoints
├── .env.example               # DIS_DATA_ROOT=./data
├── Makefile                   # setup, test, lint, stage1 … stage7 targets
├── configs/
│   ├── data.yaml              # bucket, prefix, providers, hidden classes, held-out provider, window/bandwidth params
│   ├── features.yaml          # sample rate, n_fft, hop, n_mels/linear, f_min, f_max, PCEN params
│   ├── eval.yaml              # k for kNN, HDBSCAN params, probe settings, metrics list
│   ├── model/
│   │   ├── tinycnn.yaml
│   │   └── resnet18.yaml
│   └── train/
│       ├── supervised.yaml
│       ├── simclr.yaml
│       └── biosite.yaml       # both heads, temperatures, loss weights, augmentation strengths
├── notebooks/
│   ├── 00_colab_setup.ipynb   # mount Drive, set DIS_DATA_ROOT, clone repo, pip install -e .
│   ├── 01_explore_annotations.ipynb
│   ├── 02_preprocess_check.ipynb   # spectrogram grid per class × provider
│   └── 03_perch_baseline.ipynb
├── scripts/                   # thin CLIs; all logic lives in src/
│   ├── s1_fetch_annotations.py
│   ├── s1_explore.py
│   ├── s2_select_and_download.py
│   ├── s2_build_windows.py
│   ├── s2_cache_features.py
│   ├── s3_embed_perch.py
│   ├── s4_train_supervised.py
│   ├── s5_train_simclr.py
│   ├── s7_train_biosite.py
│   ├── embed.py               # any trained checkpoint → embeddings file
│   └── evaluate.py            # any embeddings file → metrics table
├── src/dis/
│   ├── __init__.py
│   ├── paths.py
│   ├── config.py              # YAML loading + dataclasses, resolved-config dump
│   ├── utils/
│   │   ├── seed.py
│   │   ├── logging.py
│   │   └── run_dir.py         # outputs/runs/<timestamp>_<name>/ with config + git hash
│   ├── data/
│   │   ├── gcs.py             # anonymous client, list_blobs, fetch(key) → local path
│   │   ├── annotations.py     # load collated CSV, normalise columns, merge overlapping/harmonic boxes into events
│   │   ├── explore.py         # class×provider table, sample-rate per provider, strong/weak providers
│   │   ├── windows.py         # events → 5 s windows; background sampling (strong providers only)
│   │   ├── splits.py          # grouped-by-deployment split, hidden flag, held-out-provider flag
│   │   ├── schema.py          # WindowTable schema + validate()
│   │   └── datasets.py        # torch Datasets: SupervisedDataset, PairDataset(mode=simclr|cola|bio|site)
│   ├── audio/
│   │   ├── io.py              # load, mono, resample, crop/pad
│   │   ├── bandwidth.py       # shared low-pass
│   │   ├── features.py        # log-mel, linear spectrogram, PCEN
│   │   └── augment.py         # time crop, gain, random EQ, foreign-noise mix, SpecAugment (time masks; small freq masks); NO pitch shift
│   ├── models/
│   │   ├── tinycnn.py
│   │   ├── resnet.py
│   │   ├── heads.py           # ProjectionHead, LinearProbe
│   │   ├── biosite.py         # encoder → h split into h_bio / h_site, two projectors
│   │   └── perch.py           # wrapper: waveform batch → Perch embeddings
│   ├── losses/
│   │   ├── ntxent.py
│   │   └── decorrelation.py   # optional cross-covariance penalty between h_bio and h_site
│   ├── train/
│   │   ├── loop.py            # generic train/val loop, checkpointing, AMP
│   │   ├── monitors.py        # kNN monitor, per-dim embedding std (collapse), alignment/uniformity
│   │   └── schedules.py
│   └── eval/
│       ├── embeddings.py      # EmbeddingFile read/write + alignment check against window table
│       ├── novelty.py         # kNN distance, max-softmax (+ later: Mahalanobis, relative Mahalanobis)
│       ├── clustering.py      # HDBSCAN on candidates, purity per hidden class
│       ├── probes.py          # linear probe: species F1 (seen vs held-out provider), provider-ID leakage
│       ├── discovery.py       # discovery curve (clusters-ranked vs windows-ranked)
│       ├── report.py          # results table (CSV + markdown) and figures
│       └── run_eval.py        # evaluate(embeddings_path, windows_path, cfg) → metrics dict
├── tests/
│   ├── conftest.py            # tiny synthetic window table + random embeddings + synthetic audio
│   ├── test_schema.py
│   ├── test_splits.py         # no deployment crosses splits; hidden/held-out never in train
│   ├── test_audio.py          # shapes, no NaNs, silence safe, bandwidth actually removes energy above cutoff
│   ├── test_augment.py        # augmentations keep shape; pitch is unchanged
│   ├── test_datasets.py       # PairDataset positive-pair rules per mode
│   └── test_eval.py           # metrics run end-to-end on random embeddings; perfect embeddings → AUROC 1.0
└── outputs/                   # git-ignored: runs/, figures/, results/
```

Also create `data/` (git-ignored) with subfolders: `raw/`, `meta/`, `interim/`, `processed/`, `features/`, `embeddings/`.

## 5. Dependencies

Python 3.11. In `pyproject.toml`:
- core: `numpy`, `pandas`, `pyarrow`, `pyyaml`, `tqdm`, `scipy`
- audio: `soundfile`, `librosa`, `torchaudio`
- ml: `torch`, `timm`, `scikit-learn`, `hdbscan` (or `sklearn.cluster.HDBSCAN` if sklearn ≥ 1.3), `umap-learn`
- cloud: `google-cloud-storage`
- viz: `matplotlib`
- dev extras: `pytest`, `ruff`, `jupyter`
- optional extra `perch`: the Perch 2.0 dependencies. **Do not guess the loading code** — leave `models/perch.py` as a documented stub that says to follow the current Perch / perch-hoplite README.

## 6. Data contracts

### 6.1 Window table — `data/processed/windows.parquet`

| column | type | meaning |
|---|---|---|
| window_id | str | stable unique id, e.g. `{provider}_{file_stem}_{start_ms}` |
| gcs_key | str | source audio object key in the bucket |
| start_s, end_s | float | window bounds in the source file (5.0 s long) |
| label | str | class name, or `background` |
| event_id | str \| null | merged event this window is centred on |
| provider | str | data provider |
| deployment | str | deployment/recorder id — the split grouping key |
| orig_sr | int | original sample rate |
| annotation_strength | str | `strong` \| `weak` |
| split | str | `train` \| `val` \| `test` |
| is_hidden | bool | label ∈ hidden classes → never used for training |
| is_heldout_provider | bool | provider == held-out provider → never used for training |

`schema.validate()` must assert: unique window_id; no deployment appears in more than one split; no `is_hidden` or `is_heldout_provider` row has `split == "train"`; background rows come only from `strong` providers.

### 6.2 Feature caches — `data/features/`
- `waveforms/` — 32 kHz mono float32, 5 s (160,000 samples), stored in sharded `.npz` keyed by window_id. Used by Perch.
- `spectrograms/` — per `configs/features.yaml`, sharded `.npz`. Used by our models.

### 6.3 Embedding files — `data/embeddings/<name>.npz`
Keys: `window_id` (str array), `emb` (float32 [N, D]), `meta` (json string: encoder name, checkpoint, config hash, git commit). For bio/site write two files: `<name>_bio.npz`, `<name>_site.npz`. `eval/embeddings.py` must check `window_id` alignment with the window table before any metric runs.

## 7. Pipeline stages

| Stage | Script(s) | Input → Output | Gate before moving on |
|---|---|---|---|
| 1 Explore | `s1_fetch_annotations.py`, `s1_explore.py`, notebook 01 | bucket → `data/meta/*.csv`, `outputs/figures/s1_*` | class×provider table; providers, hidden classes, held-out provider written into `configs/data.yaml` |
| 2 Windows | `s2_select_and_download.py`, `s2_build_windows.py`, `s2_cache_features.py` | annotations + selected audio → `windows.parquet`, feature caches | `schema.validate()` passes; spectrogram grid looks right |
| 3 Baseline | `s3_embed_perch.py`, `evaluate.py` | waveforms → `perch.npz` → results row | full metrics table for Perch |
| 4 Supervised | `s4_train_supervised.py` | spectrograms → checkpoint → embeddings | sane macro-F1 (pipeline sanity check) |
| 5 SimCLR | `s5_train_simclr.py` | spectrograms → checkpoint → embeddings | kNN monitor rises; leakage measured |
| 6 Validate | (no new script) | compare SimCLR setup with PAM-SimCLR choices | behaviour consistent with the published setup |
| 7 Bio/site | `s7_train_biosite.py` | spectrograms → checkpoint → `_bio` / `_site` embeddings | all leakage checks pass; full comparison table |

Every script: `--config` argument, writes a run dir via `utils/run_dir.py`, idempotent (skips work whose outputs exist unless `--force`).

## 8. Evaluation (what `run_eval.py` returns)

| Metric | Definition |
|---|---|
| novelty_auroc_near / _far | kNN (k from config) distance to train known-class embeddings; AUROC hidden vs known on test rows; near = Offshore, far = the other hidden class |
| fpr_at_95tpr | same scores |
| cluster_purity | HDBSCAN on top-novelty test windows; purity per hidden class |
| heldout_provider_f1 | linear probe trained on train rows; macro-F1 on seen-provider test rows vs held-out-provider rows |
| provider_leakage | linear probe accuracy predicting provider from the embedding (lower is better for h_bio) |
| species_from_site | species probe accuracy from h_site (lower is better) |
| discovery_curve | expert decisions to find each hidden class, clusters-ranked vs windows-ranked |

Baselines get per-deployment mean subtraction as their site correction (flag in `eval.yaml`). Output: `outputs/results/<run>.csv` + a markdown table appended to `outputs/results/summary.md`.

## 9. What to build now vs. later

**Scaffold now:**
- Full folder tree, `pyproject.toml`, `.gitignore`, `.env.example`, `Makefile`, `README.md`, all YAML configs with sensible placeholder values and comments.
- `paths.py`, `config.py`, `utils/*`, `data/gcs.py` and `data/schema.py` — fully implemented (plumbing, not research).
- Every other module: typed function/class signatures, docstrings stating inputs, outputs and the rule each must follow (from this file), and `raise NotImplementedError("TODO(stage N): …")`.
- All tests in section 4, written against the contracts. They are expected to fail until the owner implements the stubs — mark them with `pytest.mark.stageN` so `pytest -m stage1` etc. runs one stage at a time.
- `notebooks/00_colab_setup.ipynb` fully working.
- `Makefile` targets: `setup`, `test`, `lint`, `stage1`…`stage7`.

**Do NOT implement (the owner will):** annotation merging, window building, split logic, feature extraction, augmentations, models, losses, training loop, novelty/clustering/probe metrics.

**Out of scope for now (ranked nice-to-haves, do not scaffold beyond a comment):** Mahalanobis/relative Mahalanobis scores, cluster-level discovery ranking features, COLA-style temporal positives (leave the `cola` mode in `PairDataset` as a stub), second test site (DCLDE 2015 LF / Caribbean data), agentic review loop, Perch fine-tuning, learnable frontends, masked-autoencoder SSL, raw-waveform encoder.

## 10. Known data traps (encode as comments/asserts where relevant)

- Weakly annotated providers: unlabeled stretches may contain calls → never sample background there.
- Some files were low-passed below ~12 kHz → the shared bandwidth must be ≤ the lowest provider cutoff; record the choice in `configs/data.yaml`.
- Some subsets annotate each harmonic separately → merge overlapping boxes into events before counting.
- Perch expects 5 s of 32 kHz waveform and computes its own spectrogram; our models use our spectrogram.
- Augmentations must never pitch-shift: frequency is a species cue.

## 11. Conventions

- `ruff` for lint/format, type hints everywhere, docstrings in Google style.
- Small functions, no notebooks containing logic that isn't in `src/`.
- Commit after each stage passes its gate.

## 12. References

- PAM-SimCLR: https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1014005
- CDPAM: https://arxiv.org/abs/2102.05109
- DCLDE 2027 dataset paper: https://www.nature.com/articles/s41597-025-05281-5
- Dataset (NCEI): https://data.noaa.gov/metaview/page?xml=NOAA/NESDIS/NGDC/MGG/passive_acoustic//iso/xml/DCLDE_2027_Killer_Whales.xml&view=getDataView
- Annotation compilation code: https://github.com/JPalmerK/DCLDE_Dataset
- SimCLR (Chen et al., 2020); COLA (Saeed et al., 2021); Wang & Isola (2020)

## 13. Implementation notes (scaffold deviations & stage-1 findings)

These record where the scaffold deviates from the spec above, and what stage-1
exploration found. Added 2026-10-04.

- **Import package is `dislib`, not `dis`.** The spec names the package `dis`, but
  that collides with Python's standard-library `dis` module (imported transitively by
  `inspect`/`dataclasses`/`pandas`), making the package unimportable either way. The
  importable package is therefore `src/dislib/` and code uses `from dislib... import`.
  The distribution name in `pyproject.toml` is still `dis`.
- **Local-first compute.** Owner's machine is an M5 Pro (20-core GPU / MPS, 24 GB, 668 GB
  free), so data + training live locally (`DIS_DATA_ROOT=./data`), not Colab/Drive.
  Drive is backup-only for `windows.parquet`, checkpoints, results. Likely exception:
  the Perch baseline (stage 3), whose JAX/TF stack has no mature Apple-Metal support —
  run that on Colab or CPU.
- **Stage-1 data facts (from the real `Annotations.csv`, 207,574 rows).** 10 providers;
  per-provider sample rates probed and recorded in `configs/data.yaml`. Hidden classes:
  near = `KW_OKW` (offshore), far = `UndBio`. Held-out provider: `UAF_NGOS`.
- **DECIDED — shared bandwidth = 8 kHz (Option A, keep all providers).** DFO_CRP records
  at 16 kHz (8 kHz usable) and is 76% of all annotations; keeping it forces an 8 kHz
  shared low-pass. Chosen because KW/HW calls live mostly < 8 kHz, so the full dataset
  is retained with the main signal intact. Revisit 12 kHz (dropping DFO_CRP + OrcaSound)
  only if 8 kHz proves too narrow. See the `bandwidth` block in `configs/data.yaml`.
- **RESOLVED — strong/weak providers.** The Nature data descriptor's per-provider
  annotation methods show only **SIMRES** is exhaustively/continuously annotated, so it
  is the sole source of true `background`; all others are detector-driven or partial and
  are weak. Recorded in `configs/data.yaml`. Known limitation: background then comes from
  one site — revisit if too thin. All class/ecotype codes are also confirmed from the
  descriptor + the local `DFOCRP_*_DatasetDescription.pdf` (incl. SAR = Southern Alaska
  Resident). Caveat: `orig_sr` varies within some providers — read it per-file.

## 14. Second project in this repo: CV whale call detector (CAP 6415)

Separate class project, added 2026-10-17. Updated 2026-12-05 to include
transformer-based and VLM detectors per professor feedback.
It shares a few low-level modules with the DIS and must never interfere with it.

**What it is.** Bounding-box detection of North Atlantic right whale upcalls on
spectrograms. Benchmarks five detector families by mAP, then tests the two best
at FP32/FP16/INT8 with TensorRT (latency, real-time factor) for on-buoy use.
Also measures mAP vs. spectrogram compression ratio (the "video coding for machines"
angle — how much can the input be compressed before accuracy drops).

**Models to benchmark (updated):**

| # | Model | Family | Why included |
|---|-------|--------|-------------|
| 1 | Classical baseline | Blur → ridge filter → threshold → boxes | No-learning lower bound |
| 2 | YOLOv8 | One-stage CNN | Speed; edge-deployment candidate |
| 3 | Faster R-CNN | Two-stage CNN | Accuracy; standard reference |
| 4 | RT-DETR | Transformer (one-stage) | Real-time transformer; added per professor feedback |
| 5 | Grounding DINO | VLM (open-vocabulary) | Text-prompted, zero-shot; added per professor feedback |

TensorRT benchmarks (FP32/FP16/INT8) on whichever model wins mAP.

**Why RT-DETR:** Real-time Detection Transformer — transformer encoder, keeps
CNN-style speed; directly comparable to YOLO on latency while adding the attention
mechanism the professor asked for.

**Why Grounding DINO:** Open-vocabulary detector prompted with text ("north atlantic
right whale upcall", "whale call"). Tests whether a VLM pretrained on general imagery
transfers to spectrograms zero-shot or with minimal fine-tuning. Result is interesting
either way: if it works, you have a detector that needs no bounding-box labels; if it
doesn't, that motivates fine-tuning or domain-specific training.

**Data.** DCLDE 2013 (NOAA NCEI, DOI 10.25921/zaea-1s39),
`gs://noaa-passive-bioacoustic/dclde/2013/`. Train on the 7-day Stellwagen set, test on
the 8-day multi-deployment set. Train on `Detected` only; report `Possibly_Detected`
separately. Annotations are Raven .csv logs; confirm begin/end time and low/high
frequency columns before building anything.

**Shared with the DIS (reuse, don't copy):** `dislib.data.gcs`, `dislib.audio.io`,
`dislib.audio.features`. These must take sample rate, n_fft, hop and f_max as
arguments, never DIS defaults. Any change to them must keep the DIS tests passing.

**Kept separate:**
- Code: `src/whaledet/`; configs: `configs/cv/`; data: `data/cv/`; outputs: `outputs/cv/`
- Never reads or writes `data/processed/windows.parquet`, `configs/data.yaml`, or
  DIS embeddings/feature caches.

**Expected layout of `src/whaledet/`:**
```
src/whaledet/
├── __init__.py
├── data/
│   ├── raven.py          # parse Raven .csv → bounding boxes
│   ├── tiles.py          # audio segment → spectrogram image with boxes
│   └── dataset.py        # torch Dataset returning (image, boxes, labels)
├── models/
│   ├── classical.py      # Gaussian blur → ridge filter → threshold → boxes
│   ├── yolo.py           # YOLOv8 wrapper (ultralytics)
│   ├── fasterrcnn.py     # torchvision Faster R-CNN, fine-tuned
│   ├── rtdetr.py         # RT-DETR wrapper (ultralytics or transformers)
│   └── grounding_dino.py # Grounding DINO wrapper; text prompt → boxes
├── eval/
│   ├── metrics.py        # mAP (COCO), latency, real-time factor
│   ├── compression.py    # JPEG/WebP compress spectrogram → re-detect → mAP curve
│   └── report.py         # results table CSV + figures
└── train/
    └── finetune.py       # fine-tune YOLO / Faster R-CNN / RT-DETR on DCLDE 2013
```

**Configs `configs/cv/`:**
```
configs/cv/
├── data.yaml             # GCS bucket, annotation columns, train/test split days
├── spectrogram.yaml      # sr, n_fft, hop, f_min, f_max for right-whale upcalls
├── yolo.yaml
├── fasterrcnn.yaml
├── rtdetr.yaml
└── grounding_dino.yaml   # text prompts, confidence threshold
```

**Compute.** Training runs locally on MPS. TensorRT export and INT8 benchmarks need
an NVIDIA GPU: run them on Colab or a Jetson only. Grounding DINO inference can run
on CPU/MPS for the zero-shot baseline; fine-tuning needs GPU.

**Same build rule as section 9:** scaffold and plumbing only. The owner implements
box conversion, the detectors, training, and evaluation logic.

**Gates:**
1. First gate: boxes drawn from the CSV line up with calls on one spectrogram.
2. Second gate: Faster R-CNN mAP > classical baseline (sanity check before transformers/VLM).
3. Final gate: full benchmark table — all 5 models × mAP + latency; compression curve;
   TensorRT results; recommendation for edge deployment.
