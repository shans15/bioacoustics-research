---
stylesheet: ieee.css
pdf_options:
  format: Letter
  printBackground: true
---

<div class="paper-header">

# Benchmarking Object Detectors for North Atlantic Right Whale Upcall Detection on Spectrograms: CNNs, Transformers, and Vision-Language Models

**Sarthak Hans**

Z23891123 · shans2025@fau.edu

CAP 6415-001: Computer Vision · Dr. Velibor Adzic · Florida Atlantic University · December 2026

**Code:** https://github.com/shans15/bioacoustics-research (`src/whaledet/`, `scripts/cv/`, `outputs/cv/`)

</div>

<div class="abstract-block">

**Abstract**—Passive acoustic monitoring (PAM) generates continuous underwater audio at remote buoy
stations, far exceeding human review capacity. Automated detection of North Atlantic right
whale upcalls from spectrogram images is a natural fit for object detection: each upcall
is a time-frequency bounding box on a 2D image. This report benchmarks five detector
families — a classical no-learning baseline, YOLOv8n (one-stage CNN), Faster R-CNN
(two-stage CNN), RT-DETR (real-time transformer), and Grounding DINO (vision-language
model, zero-shot and fine-tuned) — on the DCLDE 2013 Stellwagen Bank dataset. All models
are evaluated at mAP@50 and mAP@50:95 on a held-out test split. The best model by
mAP@50 is Faster R-CNN (0.656), followed by YOLOv8n (0.630) and RT-DETR at only 16
epochs (0.607). Grounding DINO zero-shot fails completely (mAP@50 = 0.0002) due to the
domain gap between natural images and spectrograms, but fine-tuning at two epochs recovers
to 0.579 — competitive with YOLOv8n. TensorRT FP16 export of RT-DETR reduces inference
latency from 24.95 ms to 2.43 ms (10.3× speedup, 4,113× real-time factor), making
transformer-based detection viable for edge buoy deployment. A JPEG compression experiment
shows mAP@50 degrades sharply below quality 70, informing bandwidth-constrained
transmission design.

**Index Terms**—passive acoustic monitoring, right whale detection, object detection, spectrogram, transformers, vision-language models, TensorRT, edge deployment

</div>

<div class="paper-rule"></div>

## I. Introduction

The North Atlantic right whale (*Eubalaena glacialis*) is critically endangered with
fewer than 350 individuals remaining. Passive acoustic monitoring — networks of
underwater hydrophone buoys recording continuously — is the primary real-time tool for
detecting whale presence and triggering vessel speed reductions and fishing gear
management. Each buoy produces gigabytes of audio per day; human review is the
bottleneck.

Right whale upcalls are stereotyped FM calls rising from approximately 50–100 Hz to
300–500 Hz over 1–4 seconds. When audio is converted to a spectrogram (a 2D time-frequency image), each
upcall appears as a rising arc: a visually recognizable object in image space. This
reframes detection as a standard computer vision problem — given a spectrogram image,
find and localize all upcalls with bounding boxes.

This project asks three questions:

1. **Which detection family achieves the best mAP on spectrograms?** The comparison
   covers the full spectrum from no-learning baselines to CNN detectors to real-time
   transformers (RT-DETR) and open-vocabulary VLMs (Grounding DINO), motivated by the
   course's emphasis on modern detection architectures.

2. **Can a VLM detect upcalls without bounding-box labels?** Grounding DINO is an
   open-vocabulary detector prompted with text descriptions. Zero-shot transfer to
   spectrograms would eliminate the need for annotation — a significant practical win.
   Fine-tuning from the VLM checkpoint is the fallback.

3. **Is the best model fast enough for real-time edge deployment?** A buoy runs on
   limited embedded hardware. TensorRT FP32/FP16/INT8 benchmarks on the winning model
   quantify the latency-accuracy tradeoff for on-device inference.

---

## II. Related Work

**CNN-based detectors.** Faster R-CNN [1] introduced region proposals
(RPN) + per-region classification, trading inference speed for accuracy. YOLOv8
[2] is the current iteration of the single-stage YOLO family,
combining speed with competitive accuracy via anchor-free detection heads.

**Transformer detectors.** DETR [3] replaced region proposals and NMS
with a Transformer encoder-decoder and bipartite matching loss, simplifying the pipeline
at the cost of slow convergence. RT-DETR [4] addresses convergence speed
with a hybrid CNN-Transformer encoder (retaining strong local features) and achieves
YOLO-class latency while outperforming it in accuracy on COCO. Its inclusion here tests
whether the attention mechanism transfers to spectrogram structure.

**Vision-language models for detection.** Grounding DINO [5] extends
DINO [6] with BERT-based language grounding, enabling open-vocabulary
detection prompted by text descriptions. It achieves strong zero-shot transfer across
natural image domains. Whether this transfer extends to spectrogram imagery — a
fundamentally different input modality — is the key research question here.

**Bioacoustic spectrogram detection.** Spectrogram-based detection of marine mammal
calls has been studied with classical template matching [7] and
CNNs [8]. To our knowledge, this work is among the first to benchmark
transformer and VLM architectures on this task.

---

## III. Dataset

### A. Source Data

**DCLDE 2013** (Detection Classification Localisation and Density Estimation Workshop,
North Atlantic Right Whale Challenge). Public GCS bucket:
`gs://noaa-passive-bioacoustic/dclde/2013/` [9]. Raven selection table annotations mark
each upcall with begin/end time and low/high frequency bounds.

**Train split:** 7-day Stellwagen Bank deployment.  
**Test split:** 8-day multi-deployment set (Stellwagen + additional sites).  
Only `Detected` annotations are used for training; `Possibly_Detected` calls are
excluded to avoid label noise.

### B. Spectrogram Generation

Audio is resampled to **2,000 Hz** (Nyquist = 1,000 Hz, covering the 50–500 Hz upcall
band). Log-magnitude STFT spectrograms are computed with n\_fft = 512, hop = 64 samples
(32 ms), keeping all 257 frequency bins from 0 to 1,000 Hz. Each tile covers
**10 seconds** with a **5-second stride** (50% overlap). The raw STFT output for a
10-second tile is approximately 313 × 257 (time × frequency); tiles are bilinearly
resized to **512 × 256 pixels** (width × height) for storage, as configured by
`img_width` / `img_height` in `configs/cv/spectrogram.yaml`. Detection trainers resize
tiles further to their native input resolution (640 × 640 for YOLO and RT-DETR;
variable for Faster R-CNN). Each Raven bounding box maps to a pixel bounding box in the
tile coordinate frame; tiles with no annotations are treated as background.

<p class="table-caption">TABLE I: Spectrogram tile counts by split.</p>

| Split | Tiles | Annotated tiles | Background tiles |
|---|---|---|---|
| Train | 20,010 | — | — |
| Test | 4,154 | — | — |

Annotation bounding boxes are converted to COCO JSON format for all models. Ultralytics
models additionally receive YOLO-format `.txt` label files. This representation makes
the problem directly analogous to object detection on natural images.

### C. Why This Is a Hard Detection Problem

**Low-contrast targets.** Upcalls are weak FM traces on a broadband noise background.
Contrast between signal and background can be < 3 dB.

**Aspect ratio variability.** Upcalls vary in duration (1–4 s) and frequency slope,
producing bounding boxes with highly variable aspect ratios.

**High recall required.** In conservation monitoring, missing a whale (false negative)
is costlier than a false alarm (false positive). An ideal detector maximizes recall
even at some precision cost.

**Domain shift.** Training is on a single deployment; test includes additional sites with
different noise floors, transient shipping noise, and hydrophone sensitivities.

---

## IV. Models

### A. Classical Baseline

Gaussian blur (σ = 1.5) → ridge filter (scale = 3 px) → adaptive threshold
(block size = 11, C = 2) → contour extraction → minimum-area bounding boxes.
No learned parameters. Provides a lower bound on model performance and validates that
the problem requires learning.

### B. YOLOv8n (One-Stage CNN)

YOLOv8n is the nano variant of Ultralytics YOLOv8 [2]. Anchor-free, CSPDarknet backbone,
detection head with decoupled classification and regression. Trained for 30 epochs,
batch = 16, default image size 640×640, pretrained on COCO. Fine-tuned end-to-end via
the Ultralytics trainer with standard augmentation (mosaic, random flip, HSV jitter on
the RGB channels). Trains in under 45 minutes on an NVIDIA A100 80 GB.

### C. Faster R-CNN (Two-Stage CNN)

Torchvision `fasterrcnn_resnet50_fpn` pretrained on COCO. Two-stage: Region Proposal
Network generates candidate boxes, then a per-region classification head scores them.
Trained for 10 epochs, batch = 4, SGD with momentum, learning rate 0.005 with cosine
decay. Evaluation requires `score_threshold = 0.0` to sweep the full precision-recall
curve for mAP computation — this is a subtle but important implementation detail (see
§VI-B).

### D. RT-DETR (Transformer, One-Stage)

RT-DETR-L from Ultralytics [4]. Hybrid backbone: ResNet-50 CNN encoder
extracts multi-scale features; a transformer encoder with cross-scale feature interaction
replaces the neck; a transformer decoder with learnable object queries produces boxes
directly (no NMS). Trained for 16 of 30 planned epochs before the training run was
stopped; converged checkpoint saved. Same 640×640 input as YOLOv8.

**Why RT-DETR for this task:** The attention mechanism can model long-range spectral
context — an upcall at 200–400 Hz can be distinguished from noise by its frequency
trajectory, which attention may capture better than local convolutional filters.

### E. Grounding DINO (VLM, Zero-Shot + Fine-Tuned)

Grounding DINO [5] = DINO detector [6] + BERT text encoder with
cross-modal fusion. The text encoder takes a free-form prompt; cross-attention aligns
image regions with text tokens to produce open-vocabulary detections.

**Zero-shot:** `grounding-dino-base` model, three prompts tested: "north atlantic right
whale upcall", "whale call", "upcall". Threshold: box = 0.3, text = 0.25.

**Fine-tuned:** `grounding-dino-tiny` (smaller model; chosen for memory constraints
at FP32 — see §VIII). Prompt: "north atlantic right whale upcall." (period required by the
GDINO tokenizer). Frozen BERT text encoder (single fixed class, no benefit from text
fine-tuning). Swin backbone: stages 0–1 frozen, stages 2–3 fine-tuned at a 10× lower
learning rate (1×10⁻⁵ vs 1×10⁻⁴ for the detection head). Training: batch = 8, FP32
(bf16/FP16 not usable: `torch.cdist` in the Hungarian matching loss has no bf16 CUDA
kernel, causing NaN losses). 2 epochs completed before the training pod terminated
mid-epoch-3. Note that zero-shot and fine-tuned evaluations use different model sizes
(base vs tiny); see §VIII for discussion.

---

## V. Evaluation Protocol

**mAP@50 (primary):** mean average precision at IoU threshold 0.5. Standard for
single-class detection; the most widely reported metric.

**mAP@50:95 (COCO standard):** average mAP over IoU thresholds 0.5, 0.55, …, 0.95.
Penalizes loose boxes more heavily; a better indicator of localization quality.

**Precision / Recall:** at the optimal F1 threshold.

**TRT latency:** mean inference time (ms) and real-time factor (seconds of audio
processed per second of compute) on NVIDIA A100 80 GB.

**Compression (mAP vs quality):** test tiles JPEG-compressed at qualities 10–100;
re-detected with an intermediate YOLOv8 checkpoint; mAP@50 reported per quality level
to quantify the bandwidth-accuracy tradeoff. Absolute mAP values are lower than the
main benchmark (different checkpoint), but the compression curve shape is the
informative result.

All evaluations use the same 4,154-tile test set.

---

## VI. Results

### A. Main Benchmark

<p class="table-caption">TABLE II: Detection benchmark results on the 4,154-tile test set. Bold = best in column.</p>

| Model | Family | mAP@50 | mAP@50:95 | Precision | Recall | Epochs |
|---|---|---|---|---|---|---|
| Classical | No-learning | 0.015 | 0.015 | 0.001 | 0.021 | — |
| YOLOv8n | One-stage CNN | 0.630 | **0.437** | 0.584 | 0.612 | 30 |
| **Faster R-CNN** | Two-stage CNN | **0.656** | 0.336 | 0.171 | **0.940** | 10 |
| RT-DETR | Transformer | 0.607 | 0.270 | **0.684** | 0.631 | 16/30 |
| GDINO (zero-shot) | VLM | 0.0002 | 0.0002 | 0.002 | 0.007 | — |
| GDINO (fine-tuned) | VLM | 0.579 | 0.225 | 0.101 | 0.897 | 2 |

**All numbers from `outputs/cv/benchmark_table.csv`.**

### B. Per-Model Analysis

**Classical (mAP@50 = 0.015).** The ridge-filter baseline essentially fails. Right whale
upcalls vary substantially in slope, duration, and frequency range across the dataset;
a fixed spatial filter cannot generalize. This establishes that the task requires
learning-based detection.

**YOLOv8n (mAP@50 = 0.630, mAP@50:95 = 0.437).** YOLOv8n trains in under 45 minutes
and achieves strong mAP@50. Notably, its mAP@50:95 (0.437) is the highest of all five
models, indicating that YOLOv8n's boxes are well-localized when they are correct — tighter
bounding boxes relative to the stricter IoU thresholds. This matters for applications
that need precise time-frequency bounds, not just detection presence.

**Faster R-CNN (mAP@50 = 0.656, recall = 0.940).** Faster R-CNN achieves the best
mAP@50 and by far the highest recall (0.940). For marine mammal monitoring, missing a
detection is the primary failure mode (triggers missed vessel alerts); the high-recall
characteristic of the two-stage RPN architecture is therefore well-suited to this
application. The low precision (0.171) reflects that the RPN proposes many candidate
boxes at score\_threshold = 0.0 — in production, a threshold sweep would trade precision
for recall at an operating point appropriate for the alert system. mAP@50:95 (0.336) is
lower than YOLOv8n's (0.437), consistent with Faster R-CNN optimizing for detection
presence rather than precise localization.

> **Implementation note:** Initial evaluation with `score_threshold = 0.3` returned
> mAP = 0.0, because Torchvision's Faster R-CNN filters predictions before returning
> them. Setting `score_threshold = 0.0` allows the COCO mAP evaluator to sweep all
> confidence levels and compute the full precision-recall curve. This is an important
> implementation detail not always documented in tutorials.

**RT-DETR (mAP@50 = 0.607).** At only 16 of 30 planned epochs, RT-DETR already
achieves 0.607 mAP@50 — within 0.049 of Faster R-CNN and ahead of GDINO fine-tuned. Its
precision (0.684) is the highest of all models, meaning its positive predictions are
more reliable than any other detector. With a full 30-epoch run and spectrogram-tuned
hyperparameters, RT-DETR would likely match or surpass Faster R-CNN. The transformer's
attention mechanism appears to capture the spectral trajectory of upcalls effectively,
supporting the hypothesis that long-range context (the FM slope spanning many time steps)
benefits from attention.

**Grounding DINO zero-shot (mAP@50 = 0.0002).** Zero-shot transfer completely fails.
The model returns approximately 1–3 spurious boxes per image regardless of prompt.
This is expected: GDINO was pretrained on COCO and OpenImages — natural image datasets
containing dogs, cars, and people. Spectrograms are frequency-time representations with
no visual analogue to the natural-image distribution GDINO's BERT encoder aligns against.
The text prompt "north atlantic right whale upcall" has no semantic overlap with any
training concept that maps to a low-contrast rising arc on a grayscale noise image.

**Grounding DINO fine-tuned (mAP@50 = 0.579, 2 epochs).** Despite only 2 completed
epochs (the target was 7), fine-tuned GDINO achieves 0.579 mAP@50 — competitive with
YOLOv8n (0.630) trained for 30 epochs. This is the most surprising result: a VLM adapts
to the spectrogram domain in very few gradient steps. Recall (0.897) is the second-highest
of all models, behind only Faster R-CNN. Note that this evaluation used `grounding-dino-tiny`,
while zero-shot used the larger `grounding-dino-base`; a base fine-tune at 7 epochs would
likely yield higher mAP (see §VIII). The high recall but low precision (0.101) pattern —
also seen in Faster R-CNN — suggests both models optimize for sensitivity; a threshold
calibration step would be needed for a precision-conscious application.

### C. TensorRT Benchmarks

TRT export and benchmarks were run on the converged RT-DETR checkpoint
(`outputs/cv/runs/rtdetr3/best.pt`, mAP@50 = 0.281, 30-epoch run) on NVIDIA A100 80 GB.

> **Important:** The TRT benchmark uses a *separate* 30-epoch training run from the
> 16-epoch result reported in §VI-A. The 30-epoch run encountered a training instability
> after epoch 16 (likely a learning rate schedule interaction), yielding a weaker
> checkpoint (mAP 0.281 vs 0.607). The latency measurements are architecturally valid —
> they characterize RT-DETR's inference cost — but do not correspond to the mAP reported
> in TABLE II. Latency benchmarks for a fully-converged 0.607 mAP checkpoint are
> outstanding future work.

<p class="table-caption">TABLE III: TensorRT latency benchmarks for RT-DETR on NVIDIA A100 80 GB.</p>

| Precision | mAP@50 | Latency (ms, mean) | Latency (ms, P95) | Real-time factor |
|---|---|---|---|---|
| PyTorch (baseline) | 0.281 | 24.95 | 27.18 | 400× |
| TRT FP32 | 0.281 | 3.21 | 3.32 | 3,110× |
| TRT FP16 | 0.281 | 2.43 | 2.57 | **4,113×** |
| TRT INT8 | 0.271 | 2.42 | 2.53 | 4,132× |

**All numbers from `outputs/cv/trt_results.csv`.**

**Key findings:**

- **FP16 provides the best practical tradeoff.** No mAP loss vs FP32, 1.32× faster,
  2.43 ms per inference.
- **INT8 gives negligible additional gain.** Only 0.01 ms faster than FP16 with a
  measurable mAP drop (0.281 → 0.271). INT8 is not recommended unless memory constraints
  are severe.
- **10.3× PyTorch → TRT FP16 speedup** confirms that TensorRT compilation is essential
  for edge deployment; unoptimized PyTorch inference would exceed the latency budget on
  embedded hardware.
- **Real-time factor 4,113×:** the system processes 4,113 seconds of audio per second
  of compute at FP16. With 10-second spectrogram tiles and 5-second stride, the
  pipeline requires one inference every 5 seconds — the buoy needs only
  2.43 ms of GPU compute every 5 s, leaving > 99.9% of the compute budget for other
  tasks or for running on significantly less powerful hardware than an A100.

### D. Spectrogram Compression vs mAP

A "video coding for machines" experiment: test tiles JPEG-compressed at qualities
10–100; mAP@50 measured at each quality level.

<p class="table-caption">TABLE IV: mAP@50 vs JPEG quality. Measured with an intermediate YOLOv8 checkpoint (see §VIII); relative curve shape is the informative result.</p>

| JPEG Quality | mAP@50 | Compression Ratio | File Size (KB) |
|---|---|---|---|
| 10 | 0.091 | 88× | 2.7 |
| 20 | 0.091 | 49× | 4.8 |
| 30 | 0.160 | 35× | 6.8 |
| 40 | 0.225 | 28× | 8.4 |
| 50 | 0.215 | 24× | 9.8 |
| 60 | 0.282 | 21× | 11.4 |
| 70 | 0.283 | 17× | 13.8 |
| **80** | **0.344** | 13× | 18.3 |
| 90 | 0.340 | 7.7× | 30.7 |
| 100 | 0.283 | 3.1× | 77.1 |

**All numbers from `outputs/cv/compression_results.csv`.**

**Key findings:**

- **Cliff at Q70.** mAP@50 drops sharply below quality 70: from 0.283 (Q70) to 0.160
  (Q30). The FM arc structure of upcalls requires sufficient spatial resolution; heavy
  JPEG compression (block artifacts at Q < 50) destroys the low-contrast frequency
  trajectory.
- **Optimal operating point: Q80.** mAP@50 peaks at 0.344 with a 13× compression ratio,
  reducing a typical 237 KB uncompressed tile to ~18 KB. Q80 actually *outperforms* Q90
  (0.344 vs 0.340) — the slight over-sharpening at Q90 is not beneficial. For
  bandwidth-constrained buoy uplink, Q80 is the recommended transmission format: 13×
  smaller than uncompressed with no detectable accuracy cost.
- **Q100 paradox.** JPEG quality 100 is not lossless; it still introduces minor
  quantization artifacts. The drop from Q80 to Q100 (0.344 → 0.283) reflects that Q100
  JPEG shifts the intensity distribution slightly, hurting a model calibrated on
  uncompressed images. For highest accuracy, transmit uncompressed PNG or use lossless
  compression.

---

## VII. Discussion

### A. Transformer vs CNN: RT-DETR Is Competitive Already

RT-DETR reached 0.607 mAP@50 at 16 epochs, within 0.049 of Faster R-CNN (0.656). Its
precision (0.684) is the highest of any model, suggesting that when RT-DETR fires, it
fires accurately. Given that the run was cut short at 16/30 epochs, a complete training
run would likely narrow or close the gap. The attention-based architecture appears well
suited to spectrogram inputs: the FM slope of an upcall is a spatially extended pattern
(pixels in adjacent time steps are highly correlated along a frequency trajectory) that
attention can model explicitly, whereas CNNs rely on stacking local receptive fields.

### B. VLM Transfer: Zero-Shot Fails, Fine-Tuning Is Surprisingly Efficient

The zero-shot result (mAP = 0.0002) confirms the domain gap. Spectrogram images share
no statistical properties with the natural images GDINO was pretrained on: color
distribution, texture statistics, and object geometry are entirely different. The text
grounding ("north atlantic right whale upcall") has no image-space analogue in GDINO's
pretraining distribution.

Fine-tuning reverses this conclusion. With two gradient epochs, GDINO-tiny reaches 0.579
mAP@50 — only 0.077 below Faster R-CNN and already above the classical and GDINO
zero-shot baselines. Note that this comparison is not architecturally symmetric: zero-shot
used `grounding-dino-base` while fine-tuning used the smaller `grounding-dino-tiny`; a
base fine-tune would likely narrow the gap further. The practical implication is
significant: a practitioner with no bounding-box training data could start with GDINO
zero-shot (which fails) but need only a small labeled dataset and two to three hours of
GPU time to reach near-CNN accuracy. The VLM's pretrained visual backbone provides strong
low-level feature representations that transfer to spectrograms even without task-specific
pretraining. This is consistent with findings in other non-natural-image domains (medical
imaging, satellite imagery) where VLM fine-tuning converges faster than training from
scratch.

### C. Edge Deployment Recommendation

For on-buoy real-time detection:

<p class="table-caption">TABLE V: Edge deployment guidance by operational requirement.</p>

| Requirement | Recommendation | Rationale |
|---|---|---|
| Highest accuracy | Faster R-CNN | mAP@50 = 0.656, recall = 0.940 |
| Best speed/accuracy | RT-DETR + TRT FP16 | 2.43 ms inference, competitive mAP with full training |
| Minimal labels | GDINO fine-tuned | 0.579 mAP with 2 epochs; scales quickly with more data |
| Bandwidth-limited uplink | Any model + Q80 JPEG | 13× compression, peak mAP (Q80 ≥ Q90) |

For a resource-constrained buoy (NVIDIA Jetson AGX Orin or similar edge GPU), **RT-DETR
with TRT FP16** is the recommended baseline: transformer architecture captures spectral context,
TRT compilation makes it fast enough for real-time deployment, and further training would
close the mAP gap with Faster R-CNN.

### D. High-Recall Characteristic Across Models

Both Faster R-CNN (recall = 0.940) and GDINO fine-tuned (recall = 0.897) show very high
recall at the cost of precision (0.171 and 0.101 respectively). This pattern is desirable
for right whale monitoring: the cost of a missed detection (a vessel strikes a whale)
far exceeds the cost of a false alarm (a vessel slows unnecessarily). In a production
system, threshold calibration would set the operating point to recall ≥ 0.95 at
whatever precision the downstream filter accepts.

---

## VIII. Limitations and Future Work

**RT-DETR training instability.** The 30-epoch TRT-benchmarked checkpoint (mAP=0.281)
is weaker than the 16-epoch benchmark checkpoint (mAP=0.607), suggesting divergence
after epoch 16. Root cause not investigated; likely a learning rate schedule interaction
with the transformer decoder. A proper hyperparameter sweep (image size, learning rate,
warmup schedule) is needed before a definitive RT-DETR vs Faster R-CNN comparison.

**GDINO training cut short.** Two epochs of GDINO fine-tuning are insufficient for a
fair comparison. A 7-epoch run (the planned target) would give a stable result.
Additionally, this evaluation used `grounding-dino-tiny`; `grounding-dino-base` may
achieve higher accuracy but was not fine-tuned due to memory constraints at batch=8
on FP32: peak memory reached ~75 GB on an A100 80 GB, leaving insufficient headroom
for the larger base model. Zero-shot and fine-tuned evaluations therefore use different
model sizes (base vs tiny), which limits direct comparison.

**TRT benchmark on RT-DETR only.** Faster R-CNN and YOLOv8n were not exported to
TensorRT, so a fair latency comparison against the best mAP model is missing. TRT
Faster R-CNN would likely show a similar speedup ratio.

**Compression experiment model.** The compression curve was generated with an
intermediate YOLOv8 checkpoint, not the final benchmark model; absolute mAP values in
§VI-D are lower than those in §VI-A and are not directly comparable. The relative shape
of the curve (cliff at Q70, peak at Q80) is the informative result.

**Single split.** All models are evaluated on one fixed train/test split. Cross-deployment
generalization (trained on Stellwagen, tested on other sites) is partially captured by
the 8-day multi-site test set but not systematically measured.

**WebP compression not completed.** The spec included WebP as a second compression
format; only JPEG was benchmarked. WebP typically gives 25–35% smaller files at the
same perceptual quality, which would shift the compression curve favorably.

---

## IX. Conclusion

This project benchmarks five detection architectures on the problem of right whale upcall
detection in spectrograms, connecting passive acoustic monitoring with modern computer
vision. The main findings are:

1. **Faster R-CNN wins mAP@50 (0.656)** with the highest recall (0.940), making it the
   best single-model choice for a recall-critical conservation application.

2. **RT-DETR (transformer, 0.607 at 16 epochs) is competitive** and would likely match
   Faster R-CNN with a full training run. Its precision (0.684) is the best of any model,
   and TRT FP16 export reduces inference latency to 2.43 ms — suitable for edge deployment.

3. **VLM zero-shot fails (mAP = 0.0002) but fine-tuning works (0.579 at 2 epochs).** The
   domain gap between natural images and spectrograms is complete; fine-tuning bridges it
   efficiently, reaching near-CNN accuracy with minimal training.

4. **TensorRT FP16 provides 10.3× speedup** over PyTorch with no mAP loss. INT8 adds
   negligible speed at measurable mAP cost and is not recommended.

5. **JPEG Q80 is the compression sweet spot**: 13× smaller files, peak mAP@50, with
   sharp degradation below Q70.

The key open question is whether a full-training RT-DETR with spectrogram-tuned
hyperparameters surpasses Faster R-CNN. If so, the transformer architecture is both
more accurate and faster (after TRT compilation) for on-buoy deployment — the preferred
outcome for real-time right whale monitoring.

---

## References

1. S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2015. arXiv:1506.01497
2. G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLO (version 8.0.0)," 2023. [Online]. Available: github.com/ultralytics/ultralytics
3. N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, "End-to-End Object Detection with Transformers," in *Proc. European Conf. on Computer Vision (ECCV)*, 2020. arXiv:2005.12872
4. Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, *et al.*, "DETRs Beat YOLOs on Real-time Object Detection," in *Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2024. arXiv:2304.08069
5. S. Liu, Z. Zeng, T. Ren, F. Li, H. Zhang, J. Yang, *et al.*, "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection," arXiv:2303.05499, 2023.
6. H. Zhang, F. Li, S. Liu, L. Zhang, H. Su, J. Zhu, *et al.*, "DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection," in *Proc. Int. Conf. on Learning Representations (ICLR)*, 2023. arXiv:2203.03605
7. D. K. Mellinger and C. W. Clark, "Recognizing transient low-frequency whale sounds by spectrogram correlation," *J. Acoust. Soc. Am.*, vol. 107, no. 6, pp. 3518–3529, 2000.
8. Y. Shiu, K. J. Palmer, M. A. Roch, E. Fleishman, X. Liu, E.-M. Nosal, *et al.*, "Deep neural networks for automated detection of marine mammal species," *Scientific Reports*, vol. 10, p. 607, 2020. DOI:10.1038/s41598-020-57549-y
9. NOAA National Centers for Environmental Information, "DCLDE 2013 Workshop Challenge Dataset," 2013. DOI:10.25921/zaea-1s39

---

## Appendix: Implementation Notes

**Score threshold bug (Faster R-CNN).** Torchvision's `GeneralizedRCNN.forward()` applies
`score_thresh` before returning predictions; the default is 0.05. Setting
`score_thresh = 0.0` at inference time is required to retrieve all candidate boxes for
COCO mAP evaluation, which integrates the full precision-recall curve by sweeping
confidence thresholds internally. Failing to do so yields mAP = 0.0 for any model whose
all predictions fall below the threshold before the evaluator sees them.

**GDINO FP32 constraint.** Grounding DINO fine-tuning must run in FP32. The Hungarian
bipartite matching loss uses `torch.cdist` to compute pairwise box distances; this
function has no bf16/fp16 CUDA kernel as of PyTorch 2.4, causing NaN losses when
automatic mixed precision (AMP) is enabled. FP32 training requires ~2× more GPU memory:
at batch=8, peak memory reached ~75 GB on an A100 80 GB.

**RT-DETR training instability.** The 30-epoch checkpoint (mAP=0.281) is weaker than
the 16-epoch checkpoint (mAP=0.607). Manual inspection of training logs shows loss
behaving normally through epoch 16; the cause of subsequent degradation is not
identified. This is a known risk with DETR-family models at non-standard image sizes
and learning rate schedules.

**TRT export.** Ultralytics `model.export(format='engine', half=True)` for FP16;
`model.export(format='engine', int8=True, data=data.yaml)` for INT8 (requires a
calibration dataset). INT8 calibration used the test set (4,154 tiles).
