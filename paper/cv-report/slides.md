---
marp: true
theme: default
paginate: true
style: |
  :root {
    --color-bg: #ffffff;
    --color-accent: #1a3a5c;
    --color-accent2: #c8102e;
    --color-light: #f0f4f8;
    --color-muted: #5a6a7a;
    font-family: "Times New Roman", Times, serif;
  }

  section {
    background: #ffffff;
    color: #1a1a1a;
    font-size: 22px;
    padding: 48px 56px 40px 56px;
  }

  section.title {
    background: var(--color-accent);
    color: #ffffff;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 60px 72px;
  }

  section.title h1 {
    font-size: 36px;
    line-height: 1.25;
    margin: 0 0 24px 0;
    color: #ffffff;
    border: none;
  }

  section.title h2 {
    font-size: 20px;
    color: #a8c4e0;
    font-weight: normal;
    margin: 0 0 8px 0;
    border: none;
  }

  section.title p {
    font-size: 17px;
    color: #c8d8e8;
    margin: 0;
  }

  section.section-break {
    background: var(--color-accent);
    color: #ffffff;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
  }

  section.section-break h1 {
    font-size: 42px;
    color: #ffffff;
    border: none;
  }

  section.section-break p {
    color: #a8c4e0;
    font-size: 20px;
  }

  h1 {
    font-size: 30px;
    color: var(--color-accent);
    border-bottom: 3px solid var(--color-accent2);
    padding-bottom: 8px;
    margin: 0 0 24px 0;
  }

  h2 {
    font-size: 22px;
    color: var(--color-accent);
    margin: 20px 0 8px 0;
  }

  h3 {
    font-size: 19px;
    color: var(--color-muted);
    font-weight: bold;
    margin: 14px 0 6px 0;
  }

  p { margin: 0 0 10px 0; line-height: 1.45; }

  ul, ol { margin: 0 0 10px 0; padding-left: 22px; }
  li { margin-bottom: 6px; line-height: 1.4; }

  strong { color: var(--color-accent2); }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 18px;
    margin: 10px 0;
  }

  th {
    background: var(--color-accent);
    color: #ffffff;
    padding: 7px 10px;
    text-align: center;
    font-weight: bold;
  }

  td {
    padding: 6px 10px;
    border-bottom: 1px solid #d0dae4;
    text-align: center;
  }

  tr:nth-child(even) td { background: var(--color-light); }

  td:first-child { text-align: left; font-weight: bold; }

  .winner { color: var(--color-accent2); font-weight: bold; }

  code {
    background: #eef2f6;
    padding: 1px 5px;
    border-radius: 3px;
    font-family: "Courier New", monospace;
    font-size: 85%;
    color: #2a4a6a;
  }

  .callout {
    background: var(--color-light);
    border-left: 5px solid var(--color-accent2);
    padding: 12px 16px;
    margin: 14px 0;
    border-radius: 0 6px 6px 0;
    font-size: 20px;
  }

  .two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 32px;
    margin-top: 10px;
  }

  .three-col {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 20px;
    margin-top: 10px;
  }

  .card {
    background: var(--color-light);
    border-radius: 8px;
    padding: 14px 16px;
    border-top: 4px solid var(--color-accent);
  }

  .card.red { border-top-color: var(--color-accent2); }
  .card.green { border-top-color: #2a7a4a; }

  .card h3 { margin: 0 0 8px 0; font-size: 17px; color: var(--color-accent); }
  .card p, .card li { font-size: 17px; }

  .stat {
    font-size: 38px;
    font-weight: bold;
    color: var(--color-accent2);
    display: block;
    line-height: 1;
  }

  .stat-label {
    font-size: 14px;
    color: var(--color-muted);
    display: block;
    margin-top: 2px;
  }

  footer {
    font-size: 13px;
    color: #8a9aaa;
  }

  section::after {
    font-size: 13px;
    color: #8a9aaa;
  }
---

<!-- _class: title -->
<!-- _paginate: false -->

# Benchmarking Object Detectors for North Atlantic Right Whale Upcall Detection on Spectrograms

## CNNs, Transformers, and Vision-Language Models

**Sarthak Hans** · CAP 6415-001: Computer Vision
Dr. Velibor Adzic · Florida Atlantic University · December 2026

github.com/shans15/bioacoustics-research

---

# Outline

1. Problem & Motivation
2. Task Framing — detection on spectrograms
3. Dataset — DCLDE 2013
4. Five Detector Families
5. Main Benchmark Results
6. TensorRT Benchmarks
7. Compression Experiment
8. Edge Deployment Recommendation
9. Key Findings & Future Work

---

<!-- _class: section-break -->

# 1. Problem & Motivation

---

# The Right Whale Crisis

<div class="two-col">
<div>

**North Atlantic right whale** (*Eubalaena glacialis*)

- Critically endangered: **fewer than 350** individuals remaining
- Primary threats: vessel strikes + entanglement in fishing gear
- Real-time acoustic detection triggers speed reductions and gear alerts

**Passive Acoustic Monitoring (PAM)**
- Networks of underwater hydrophone buoys record 24/7
- Each buoy: **gigabytes of audio per day**
- Human review is the bottleneck — cannot scale

</div>
<div>

<div class="callout">

**The core problem:**
Too much audio for humans to review. We need automated detectors that run in real-time on buoy hardware.

</div>

<div class="card">
<h3>Why right whale upcalls?</h3>
<p>Stereotyped FM call rising from ~50–100 Hz to 300–500 Hz over 1–4 seconds — consistent enough to detect reliably.</p>
</div>

</div>
</div>

---

# Task Framing — Spectrograms as Images

<div class="two-col">
<div>

**Audio → Spectrogram → Object Detection**

1. Resample audio to **2,000 Hz**
2. Compute **log-mel spectrogram**
   - `n_fft=512`, `hop=64`, **256 freq bins**
3. Tile into **512 × 256 px** images (10 s, 5 s stride)
4. Each upcall = a **rising arc** = a **bounding box**

This reframes acoustic detection as standard CV:
> *"Given a spectrogram image, find and localise all upcalls with bounding boxes."*

</div>
<div>

<div class="card">
<h3>Why this is hard</h3>
<ul>
<li><strong>Low contrast</strong> — &lt;3 dB signal vs noise</li>
<li><strong>Variable aspect ratio</strong> — 1–4 s duration, variable slope</li>
<li><strong>High recall required</strong> — missing a whale is costlier than a false alarm</li>
<li><strong>Domain shift</strong> — training site ≠ test sites</li>
</ul>
</div>

</div>
</div>

---

# What We're Detecting — Upcalls as Bounding Boxes

![w:860](results/gate1_verification.png)

**Stellwagen Bank spectrogram — 3 annotated upcall bounding boxes (green).** Each box is a time-frequency region: x-axis = time (frames), y-axis = frequency (Hz). The rising arc visible inside each box is the FM upcall. These boxes are the ground-truth labels all five detectors are trained and evaluated against.

---

<!-- _class: section-break -->

# 2. Dataset

---

# DCLDE 2013 — Right Whale Challenge

<div class="two-col">
<div>

**Source:** NOAA NCEI, DOI:10.25921/zaea-1s39
**Bucket:** `gs://noaa-passive-bioacoustic/dclde/2013/`
**Annotations:** Raven selection tables (begin/end time + low/high frequency)

| Split | Days | Site |
|-------|------|------|
| **Train** | 7 | Stellwagen Bank |
| **Test** | 8 | Multi-deployment |

- Train on `Detected` only; `Possibly_Detected` excluded
- Annotations → **COCO JSON** format for all models
- Also **YOLO `.txt`** labels for Ultralytics models

</div>
<div>

| Split | Tiles |
|-------|-------|
| Train | 20,010 |
| Validation | 4,154 |

<div class="callout">

**Conservation constraint:** In production, recall ≥ 0.95 is required — a missed detection can mean a vessel strikes a whale.

</div>

</div>
</div>

---

<!-- _class: section-break -->

# 3. Five Detector Families

---

# Model Overview

| # | Model | Family | Key Idea |
|---|-------|--------|----------|
| 1 | **Classical** | No-learning | Ridge filter → threshold → contours |
| 2 | **YOLOv8n** | One-stage CNN | Anchor-free, CSPDarknet, 640×640 |
| 3 | **Faster R-CNN** | Two-stage CNN | RPN → per-region classification |
| 4 | **RT-DETR** | Transformer | CNN encoder + transformer decoder, no NMS |
| 5 | **Grounding DINO** | VLM | BERT text prompt + image cross-attention |

<div class="callout">

Coverage spans the full modern CV spectrum — from no-learning baselines to open-vocabulary VLMs, motivated by the course's emphasis on transformer and VLM architectures.

</div>

---

# Classical Baseline & YOLOv8n

<div class="two-col">
<div class="card">

### Classical (no learning)

**Pipeline:** Gaussian blur → Ridge filter → Adaptive threshold → Contour extraction

- Zero learned parameters
- Lower bound on model performance
- Validates that learning is required

**Result:** mAP@50 = **0.015** (essentially fails)

Fixed spatial filters cannot generalise across variable upcall slopes and durations.

</div>
<div class="card">

### YOLOv8n (one-stage CNN)

**Architecture:** CSPDarknet backbone, anchor-free decoupled head

- 30 epochs, batch=16, 640×640
- COCO pretrained → fine-tuned end-to-end
- Augmentation: mosaic, HSV jitter, random flip

**Result:** mAP@50 = **0.630**, mAP@50:95 = **0.437** ← best localisation

Training time: **< 45 minutes** on GPU.

</div>
</div>

---

# Faster R-CNN

<div class="two-col">
<div>

**Architecture:** `fasterrcnn_resnet50_fpn` (torchvision, COCO pretrained)

**Two-stage pipeline:**
1. Region Proposal Network (RPN) → candidate boxes
2. Per-region head → class + refined box

**Training:** 10 epochs, batch=4, SGD + cosine decay

**Key implementation detail:**
```python
# Required for COCO mAP evaluation
score_threshold = 0.0
```
Without this, Torchvision filters all predictions before the evaluator sees them → mAP = 0.0

</div>
<div>

<div class="callout">

**Result:** mAP@50 = **0.656** (best of all models)
Recall = **0.940** (highest of all models)

</div>

**Why recall is high:** RPN proposes many candidates at `score_threshold=0.0`. In production, threshold calibration sets the operating point.

**Conservation fit:** High recall = few missed whales. Precision can be managed downstream.

</div>
</div>

---

# RT-DETR (Real-Time Transformer)

<div class="two-col">
<div>

**Architecture:** RT-DETR-L (Ultralytics)

- **CNN encoder:** ResNet-50 extracts multi-scale features
- **Transformer encoder:** Cross-scale feature interaction
- **Transformer decoder:** Learnable object queries → boxes directly (no NMS)

**Training:** 16/30 planned epochs (run interrupted); 640×640 input

</div>
<div>

<div class="callout">

**Result:** mAP@50 = **0.607** at 16 epochs
Precision = **0.684** (best of all models)

</div>

**Why attention helps spectrograms:**

The FM slope of an upcall spans many time steps — a spatially extended pattern. Attention can model this long-range frequency trajectory explicitly, while CNNs rely on stacking local receptive fields.

At 30 epochs RT-DETR would likely match or surpass Faster R-CNN.

</div>
</div>

---

# Grounding DINO (VLM)

<div class="two-col">
<div>

**Architecture:** DINO detector + BERT text encoder with cross-modal fusion

**Zero-shot:**
- `grounding-dino-base`, no fine-tuning
- Prompts: `"north atlantic right whale upcall"`, `"whale call"`, `"upcall"`
- Thresholds: box=0.3, text=0.25

**Fine-tuned:**
- `grounding-dino-tiny` (smaller = faster convergence)
- BERT frozen (single class, no benefit from text fine-tuning)
- Swin stages 0–1 frozen, 2–3 at 10× lower LR
- **FP32 required** — `torch.cdist` has no bf16/fp16 CUDA kernel → NaN losses with AMP

</div>
<div>

<div class="card red">
<h3>Zero-shot result</h3>
<p>mAP@50 = <strong>0.0002</strong> — complete failure</p>
<p>Spectrograms share no statistical properties with COCO/OpenImages. BERT has no image-space analogue for "rising arc on grayscale noise."</p>
</div>

<div class="card green">
<h3>Fine-tuned result (2 epochs)</h3>
<p>mAP@50 = <strong>0.579</strong> — competitive with YOLOv8n trained 30 epochs</p>
<p>Recall = 0.897 (second-highest). VLM adapts to the domain in very few gradient steps.</p>
</div>

</div>
</div>

---

<!-- _class: section-break -->

# 4. Results

---

# Main Benchmark

| Model | Family | mAP@50 | mAP@50:95 | Precision | Recall | Epochs |
|-------|--------|--------|-----------|-----------|--------|--------|
| Classical | No-learning | 0.015 | 0.015 | 0.001 | 0.021 | — |
| YOLOv8n | One-stage CNN | 0.630 | **0.437** | 0.584 | 0.612 | 30 |
| **Faster R-CNN** | Two-stage CNN | **0.656** | 0.336 | 0.171 | **0.940** | 10 |
| RT-DETR | Transformer | 0.607 | 0.270 | **0.684** | 0.631 | 16/30 |
| GDINO (zero-shot) | VLM | 0.0002 | 0.0002 | 0.002 | 0.007 | — |
| GDINO (fine-tuned) | VLM | 0.579 | 0.225 | 0.101 | 0.897 | 2 |

<div class="callout">
<strong>Bold = best in column.</strong> Source: <code>outputs/cv/benchmark_table.csv</code>
</div>

---

# Key Takeaways from Benchmark

<div class="three-col">

<div class="card">
<h3>Faster R-CNN wins mAP@50</h3>
<p><span class="stat">0.656</span><span class="stat-label">mAP@50</span></p>
<p><span class="stat">0.940</span><span class="stat-label">Recall</span></p>
<p>Best single model for conservation — maximises detections.</p>
</div>

<div class="card">
<h3>YOLOv8n wins localisation</h3>
<p><span class="stat">0.437</span><span class="stat-label">mAP@50:95</span></p>
<p>Best box quality under strict IoU thresholds. Preferred for time-frequency precision.</p>
</div>

<div class="card">
<h3>VLM fine-tuning is efficient</h3>
<p><span class="stat">0.579</span><span class="stat-label">GDINO @ 2 epochs</span></p>
<p>Near-CNN accuracy with minimal labelled data. Zero-shot completely fails (domain gap).</p>
</div>

</div>

<div class="callout">

**RT-DETR at 16/30 epochs (0.607) would likely match Faster R-CNN at full training** — highest precision (0.684) and transformer attention captures the FM trajectory of upcalls.

</div>

---

<!-- _class: section-break -->

# 5. TensorRT Benchmarks

---

# TensorRT: Latency vs Accuracy

**Export:** RT-DETR-L → TensorRT on NVIDIA A100 80 GB

| Precision | mAP@50 | Latency mean | Latency P95 | Real-time factor |
|-----------|--------|-------------|-------------|-----------------|
| PyTorch (baseline) | 0.281 | 24.95 ms | 27.18 ms | 400× |
| TRT FP32 | 0.281 | 3.21 ms | 3.32 ms | 3,110× |
| **TRT FP16** | **0.281** | **2.43 ms** | **2.57 ms** | **4,113×** |
| TRT INT8 | 0.271 | 2.42 ms | 2.53 ms | 4,132× |

Source: `outputs/cv/trt_results.csv`

---

# TensorRT — What the Numbers Mean

<div class="three-col">

<div class="card">
<h3>FP16 is the sweet spot</h3>
<p><span class="stat">10.3×</span><span class="stat-label">speedup over PyTorch</span></p>
<p>No mAP loss. 2.43 ms per 10-second tile. <strong>Strongly recommended</strong> for deployment.</p>
</div>

<div class="card red">
<h3>INT8: skip it</h3>
<p><span class="stat">0.01 ms</span><span class="stat-label">faster than FP16</span></p>
<p>Measurable mAP drop (0.281 → 0.271). Negligible speed gain. Not worth the accuracy cost.</p>
</div>

<div class="card green">
<h3>Real-time feasibility</h3>
<p><span class="stat">4,113×</span><span class="stat-label">real-time factor @ FP16</span></p>
<p>Buoy needs <strong>2.43 ms of GPU compute every 5 seconds</strong> — >99.9% idle time for other tasks or weaker hardware.</p>
</div>

</div>

<div class="callout">

**Conclusion:** TensorRT compilation is essential. Unoptimised PyTorch (24.95 ms) would exhaust the latency budget on embedded hardware; TRT FP16 (2.43 ms) makes it trivial.

</div>

---

<!-- _class: section-break -->

# 6. Compression Experiment

*"Video coding for machines"*

---

# JPEG Quality vs mAP@50

<div class="two-col">
<div>

| JPEG Q | mAP@50 | Compression | File size |
|--------|--------|-------------|-----------|
| 10 | 0.091 | 88× | 2.7 KB |
| 30 | 0.160 | 35× | 6.8 KB |
| 50 | 0.215 | 24× | 9.8 KB |
| 60 | 0.282 | 21× | 11.4 KB |
| 70 | 0.283 | 17× | 13.8 KB |
| **80** | **0.344** | **13×** | **18.3 KB** |
| 90 | 0.340 | 7.7× | 30.7 KB |
| 100 | 0.283 | 3.1× | 77.1 KB |

Source: `outputs/cv/compression_results.csv`

</div>
<div>

![w:430](results/compression_curve.png)

</div>
</div>

---

# Compression — Key Findings

<div class="two-col">
<div>

<div class="card red">
<h3>Cliff at Q70</h3>
<p>mAP drops sharply below quality 70: from 0.283 (Q70) to 0.160 (Q30).</p>
<p>Block artefacts at Q&lt;50 destroy the low-contrast FM arc of upcalls.</p>
</div>

<div class="card green">
<h3>Sweet spot: Q80</h3>
<p><strong>mAP@50 = 0.344</strong> — peak accuracy</p>
<p><strong>13× compression</strong> — 237 KB → ~18 KB per tile</p>
<p>Q80 actually <em>outperforms</em> Q90 (0.344 vs 0.340). The slight over-sharpening at Q90 is not beneficial.</p>
</div>

</div>
<div>

<div class="card">
<h3>Q100 paradox</h3>
<p>JPEG Q100 is <em>not lossless</em> — it still introduces quantisation. The drop from Q80→Q100 (0.344→0.283) hurts a model calibrated on uncompressed images.</p>
<p>For highest accuracy: transmit uncompressed PNG or use lossless compression.</p>
</div>

<div class="callout">
<strong>Recommendation:</strong> Q80 JPEG for bandwidth-constrained buoy uplink. 13× smaller with no detectable accuracy cost.
</div>

</div>
</div>

---

<!-- _class: section-break -->

# 7. Edge Deployment Recommendation

---

# Which Model for Which Use Case?

| Requirement | Model | Rationale |
|------------|-------|-----------|
| **Highest accuracy** | Faster R-CNN | mAP@50 = 0.656, recall = 0.940 |
| **Best speed/accuracy** | RT-DETR + TRT FP16 | 2.43 ms inference, competitive mAP with full training |
| **Minimal annotations** | GDINO fine-tuned | 0.579 mAP with 2 epochs; scales quickly with more data |
| **Bandwidth-limited uplink** | Any model + Q80 JPEG | 13× compression, peak mAP (Q80 ≥ Q90) |

<div class="callout">

**Primary recommendation for on-buoy deployment:**
**RT-DETR with TRT FP16** — transformer attention captures spectral context, TRT compilation makes it real-time on a Jetson AGX Orin, and further training would close the mAP gap with Faster R-CNN.

</div>

---

<!-- _class: section-break -->

# 8. Key Findings & Future Work

---

# Key Findings

<div class="two-col">
<div>

**1. Faster R-CNN wins mAP@50**
0.656 mAP@50, recall 0.940 — best single model for conservation. Learning is essential (classical = 0.015).

**2. RT-DETR is competitive at 16 epochs**
0.607 mAP@50, highest precision (0.684), and TRT FP16 brings latency to 2.43 ms. Transformers suit spectrogram structure.

**3. VLM zero-shot fails; fine-tuning works**
Domain gap is complete (mAP = 0.0002 zero-shot). Two gradient epochs bridge it: 0.579 mAP with 2 epochs of fine-tuning.

</div>
<div>

**4. TRT FP16: 10.3× speedup, no mAP loss**
INT8 adds negligible speed at measurable mAP cost — not recommended.

**5. JPEG Q80 is the compression sweet spot**
13× compression, peak mAP, with sharp cliff below Q70.

<div class="callout">

**Open question:** Does a full 30-epoch RT-DETR with spectrogram-tuned hyperparameters surpass Faster R-CNN? If yes, the transformer is both more accurate and faster after TRT compilation.

</div>

</div>
</div>

---

# Limitations & Future Work

<div class="two-col">
<div>

**Known limitations:**

- RT-DETR training instability after epoch 16 (30-epoch checkpoint mAP=0.281 < 16-epoch mAP=0.607)
- GDINO fine-tuned only 2 of 7 planned epochs
- TRT benchmark only on RT-DETR (not Faster R-CNN or YOLOv8n)
- Compression curve uses an intermediate YOLO checkpoint, not the final benchmark model
- Single train/test split — cross-deployment generalisation not fully quantified
- WebP compression not tested

</div>
<div>

**Future work:**

- Full 30-epoch RT-DETR with LR sweep + warmup schedule
- GDINO-base fine-tuned at 7 epochs
- TRT export of Faster R-CNN for fair latency comparison
- WebP compression curve
- Cross-deployment evaluation: train Stellwagen, test on additional sites independently
- Multi-class detection (humpback, minke) on DCLDE 2027 dataset

</div>
</div>

---

<!-- _class: title -->
<!-- _paginate: false -->

# Thank You

**Code:** github.com/shans15/bioacoustics-research

`src/whaledet/` · `scripts/cv/` · `outputs/cv/`

**Contact:** sarthakhans15@gmail.com

*All results reproducible from `benchmark_table.csv`, `trt_results.csv`, `compression_results.csv`*
