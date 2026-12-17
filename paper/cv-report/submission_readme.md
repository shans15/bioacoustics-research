# CAP 6415-001 Final Project Submission
**Student:** Sarthak Hans  
**Course:** CAP 6415-001 — Computer Vision  
**Instructor:** Dr. Velibor Adzic  
**Date:** December 2026  
**GitHub:** https://github.com/shans15/bioacoustics-research (branch: `paper`)
**Paper (TMLR):** [`Hans_CAP6415_Report_TMLR.pdf`](Hans_CAP6415_Report_TMLR.pdf)
**Slides:** [`Hans_CAP6415_Slides.pdf`](Hans_CAP6415_Slides.pdf)
**Video:** https://youtu.be/PFHXXtiais0

---

## Contents

| Path | Description |
|------|-------------|
| `Hans_CAP6415_Report.pdf` | Main report (IEEE two-column format, 8 pages) |
| `code/whaledet/` | Python package — data loading, model wrappers, eval, training |
| `code/scripts/` | Entry-point scripts for benchmarking and training |
| `code/configs/cv/` | YAML configs for all models and spectrogram parameters |
| `results/benchmark_table.csv` | mAP@50, mAP@50:95, precision, recall for all 5 models |
| `results/trt_results.csv` | TensorRT FP32/FP16/INT8 latency benchmarks |
| `results/compression_results.csv` | JPEG quality vs mAP@50 compression curve data |
| `results/compression_curve.png` | Compression curve figure |
| `results/gate1_verification.png` | Annotation alignment verification (gate 1 check) |

## How to Reproduce

```bash
# Install dependencies (from repo root)
pip install -e ".[cv]"

# Run the full benchmark (requires DCLDE 2013 tiles in data/cv/)
python code/scripts/cv_benchmark.py --config code/configs/cv/

# Zero-shot Grounding DINO evaluation
python code/scripts/cv_grounding_dino_zero_shot.py

# Fine-tune Grounding DINO
python code/scripts/train_gdino.py
```

## Key Results (from report §6)

| Model | Family | mAP@50 | mAP@50:95 | Recall |
|-------|--------|--------|-----------|--------|
| Classical | No-learning | 0.015 | 0.015 | 0.021 |
| YOLOv8n | One-stage CNN | 0.630 | **0.437** | 0.612 |
| **Faster R-CNN** | Two-stage CNN | **0.656** | 0.336 | **0.940** |
| RT-DETR | Transformer | 0.607 | 0.270 | 0.631 |
| GDINO (zero-shot) | VLM | 0.0002 | 0.0002 | 0.007 |
| GDINO (fine-tuned) | VLM | 0.579 | 0.225 | 0.897 |

TensorRT FP16 export of RT-DETR: **2.43 ms** inference (10.3× PyTorch speedup, 4,113× real-time factor).
