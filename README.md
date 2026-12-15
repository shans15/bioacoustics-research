# bioacoustics-research

This repository contains two projects:

1. **DIS** — Disentangled self-supervised learning for marine novelty detection (FAU EEL 6930 Directed Independent Study, Advisor: Prof. Ali K. Ibrahim)
2. **CV** — Benchmarking object detectors for North Atlantic right whale upcall detection on spectrograms (FAU CAP 6415-001 Computer Vision, Instructor: Dr. Velibor Adzic)

---

## DIS: Disentangled SSL for Marine Novelty Detection

**Research question.** Does a self-supervised encoder trained to separate *what made a
sound* (biology) from *how it was recorded* (site, hydrophone, gain) detect **unknown**
marine sounds, and hold up at **unseen sites**, better than (a) Google's Perch 2.0 and
(b) a plain single-embedding SimCLR encoder?

**Paper:** [`paper/dis-report/dis_report_formatted.pdf`](paper/dis-report/dis_report_formatted.pdf)

**Slides:** [`dis-submission/Hans_DIS_Slides.pdf`](dis-submission/Hans_DIS_Slides.pdf)

**Walkthrough video:** _coming soon_

**Key results (branch: `paper`):**

| Model | Near-AUROC | Far-AUROC | FPR@95 | Provider leakage |
|---|---|---|---|---|
| Perch 2.0 | 0.556 | **0.627** | 0.823 | **0.710** |
| SimCLR ep150 | **0.637** | 0.547 | 0.865 | 0.798 |
| BioSite h_bio | 0.542 | 0.465 | 0.932 | 0.990 |
| BioSite h_site | 0.580 | 0.543 | 0.896 | 0.993 |

See [`CLAUDE.md`](./CLAUDE.md) for the full project spec.

---

## CV: Right Whale Upcall Detection (CAP 6415-001)

Benchmarks five detector families — classical, YOLOv8n, Faster R-CNN, RT-DETR, and Grounding DINO — on DCLDE 2013 Stellwagen Bank spectrograms. Includes TensorRT FP16 latency benchmarks and a JPEG compression vs. mAP experiment.

**Paper (TMLR format):** [`paper/cv-report/tmlr/main.pdf`](paper/cv-report/tmlr/main.pdf)

**Slides:** [`cap6415-finalproject-shans/Hans_CAP6415_Slides.pdf`](cap6415-finalproject-shans/Hans_CAP6415_Slides.pdf)

**Walkthrough video:** _coming soon_

**Code:** `src/whaledet/` · **Configs:** `configs/cv/` · **Scripts:** `scripts/cv/` · **Results:** `outputs/cv/`

**Key results:**

| Model | mAP@50 | Recall | Notes |
|---|---|---|---|
| Classical | 0.015 | 0.021 | No-learning lower bound |
| YOLOv8n | 0.630 | 0.612 | Best mAP@50:95 (0.437) |
| **Faster R-CNN** | **0.656** | **0.940** | Best overall; highest recall |
| RT-DETR | 0.607 | 0.631 | 16/30 epochs; best precision (0.684) |
| GDINO zero-shot | 0.0002 | 0.007 | Domain gap: fails completely |
| GDINO fine-tuned | 0.579 | 0.897 | 2 epochs; competitive with YOLOv8n |

TRT FP16 latency: **2.43 ms** per tile (10.3× speedup, 4,113× real-time factor on A100).

---

## DIS Setup

```bash
python -m venv .venv && source .venv/bin/activate
make setup            # pip install -e ".[dev]"
cp .env.example .env  # set DIS_DATA_ROOT if not ./data
make test             # contracts (many are expected to fail until stubs are implemented)
```

On Colab, run `notebooks/00_colab_setup.ipynb` first: it mounts Drive, sets
`DIS_DATA_ROOT=/content/drive/MyDrive/dis/data`, clones the repo and `pip install -e .`.

## Pipeline

Run one stage at a time. Each stage has a gate (see `CLAUDE.md` section 7) that must
pass before moving on. Scripts are idempotent — pass `--force` to recompute.

| Stage | Make target | What it does |
|---|---|---|
| 1 Explore | `make stage1` | Fetch + explore annotations; fill `configs/data.yaml` |
| 2 Windows | `make stage2` | Build the frozen `windows.parquet` + feature caches |
| 3 Baseline | `make stage3` | Perch 2.0 embeddings → metrics |
| 4 Supervised | `make stage4` | Supervised sanity-check encoder |
| 5 SimCLR | `make stage5` | Plain single-embedding SSL baseline |
| 6 Validate | `make stage6` | Compare against PAM-SimCLR choices |
| 7 Bio/site | `make stage7` | Disentangled two-head encoder + full comparison |

Run the per-stage test markers alongside: `pytest -m stage2`, etc.

## Status

Scaffold only. Plumbing (`paths`, `config`, `utils`, `data/gcs`, `data/schema`) is
implemented; research logic (models, losses, training, metrics, windowing,
augmentations) is left as typed stubs raising `NotImplementedError` for the owner to
implement stage by stage. See `CLAUDE.md` section 9.
