---
stylesheet: ../cv-report/ieee.css
pdf_options:
  format: Letter
  printBackground: true
---

<div class="paper-header">

# Disentangled Self-Supervised Representations for Marine Novelty Detection

**Sarthak Hans**

Z23891123 · shans2025@fau.edu

FAU Directed Independent Study · Advisor: Prof. Ali K. Ibrahim · Dept. of EECS · Florida Atlantic University · December 2026

**Code:** github.com/shans15/bioacoustics-research (branch: `paper`) · *Preliminary results — single seed; open issues in Appendix B.*

</div>

<div class="abstract-block">

**Abstract**—This study investigates whether a self-supervised encoder trained to separate acoustic *content* (biology: species, call type) from recording *context* (site, hydrophone, gain) can detect unknown marine sounds more reliably than existing baselines under site shift. A two-head BioSite encoder (h_bio / h_site, ResNet18 backbone, CDPAM framework) is trained on 87,291 five-second windows from the DCLDE 2027 killer whale dataset (10 providers, 23 locations) and evaluated against Perch 2.0, a supervised ResNet18 baseline, and SimCLR using kNN novelty detection, linear probes, and cluster purity — all through a single uniform evaluation pipeline. The core disentanglement hypotheses are not supported: h_bio provider leakage (0.990) exceeds SimCLR (0.798), and h_bio far-AUROC (0.465) is below chance. The DCLDE 2027 benchmark — frozen deployment-grouped splits, hidden classes, and uniform evaluation pipeline — is a reusable contribution independent of these results.

**Index Terms**—passive acoustic monitoring, self-supervised learning, novelty detection, disentangled representations, killer whale, contrastive learning, out-of-distribution detection, DCLDE 2027

</div>

<div class="paper-rule"></div>

## I. Literature Review

### A. Passive Acoustic Monitoring and the Annotation Bottleneck

Passive acoustic monitoring (PAM) deploys hydrophones and autonomous recording units to capture underwater soundscapes over days, months, or years. The DCLDE 2027 killer whale dataset [8] illustrates the scale: recordings from 10 data providers spanning 23 locations across the northeast Pacific, covering approximately ten years (May 2013–April 2023) and 1.6 TB of audio, with over 225,000 bounding-box annotations. The annotation bottleneck has two important consequences: labelled examples are scarce relative to total audio volume (motivating self-supervised pre-training), and classifiers trained on known sounds cannot flag unknown ones — the central evaluation task of this study.

The killer whale context adds further difficulty. The three ecotypes (*Orcinus orca*) — Resident, Bigg's/Transient, and Offshore — produce acoustically distinct calls, but recordings were collected across a decade at heterogeneous sites by independent research groups using different hydrophone models, gain settings, and sampling rates (16 to 256 kHz).

### B. Self-Supervised Learning for Audio

Chen et al. [3] introduced SimCLR: create two augmented views of the same input, encode both with a shared backbone plus projection MLP, and minimize the NT-Xent contrastive loss. Wang and Isola [13] formalized two geometric desiderata: *alignment* (positive pairs nearby) and *uniformity* (uniform marginal distribution on the unit hypersphere). Saeed et al. [9] adapted contrastive learning to audio in the COLA framework.

A shared limitation across all single-embedding SSL methods is that the representation conflates acoustic content with recording conditions. When the downstream task is cross-site generalization or novelty detection under site shift, this conflation causes false novelty signals: an in-distribution sound recorded at a new site appears novel due to the unfamiliar noise floor, not its biological content.

### C. Self-Supervised Learning for Bioacoustics

Acs, Ibrahim, Zhuang, and Chérubin [1] (PAM-SimCLR) applied contrastive learning to PAM of marine soundscapes, demonstrating contrastive SSL pre-training outperforms MFCC-based features and VAE+GMM on cluster quality in Caribbean reef recordings. The current study extends the comparison to killer whales (DCLDE 2027) and Perch 2.0, and adds explicit modeling of recording-condition variation — the gap PAM-SimCLR leaves open.

### D. Bioacoustic Foundation Models

Google DeepMind's Perch 2.0 [12] is a large-scale bioacoustic foundation model pretrained on a multi-taxa corpus and producing 1,536-dimensional embeddings. It achieves state-of-the-art performance on BirdSet and BEANS benchmarks and, critically for this study, outperforms specialised marine models on marine transfer tasks despite having almost no marine training data. This study evaluates Perch 2.0 as the third baseline; a bird-pretrained model that already transfers well to killer whale sounds raises the bar for domain-specific SSL.

### E. Disentangled Representation Learning

The direct methodological ancestor is CDPAM [6], which splits the encoder output into a *content* subspace and an *acoustic* subspace, each trained with a different contrastive positive-pair rule. The current study adapts this split to the PAM setting: a *biology head* (h_bio, 256 dimensions) trained so that two independent augmented views of the same 5-second window form a positive pair, and a *site head* (h_site, 256 dimensions) trained so that two different events from the same deployment form a positive pair.

### F. Out-of-Distribution and Novelty Detection

Sun et al. [11] proposed the kNN distance score: use the distance to the k-th nearest training-set neighbour as the novelty score. The non-parametric property is desirable in the low-data PAM setting where reliable covariance estimation per species is infeasible. This study uses kNN distance (k=20) as its primary novelty score.

### G. Domain Shift in PAM

Spadon et al. [10] quantified empirically that random cross-validation overstates transfer performance in PAM: a model achieving 0.661 ROC-AUC under random validation drops to 0.612 under station-grouped validation. This study applies deployment-grouped splits throughout; no window from a held-out deployment appears in training.

### H. Gap and Contribution

No prior work has evaluated whether disentangled SSL representations — with one head explicitly trained for biological content independent of recording conditions — improve novelty detection of unseen killer whale ecotypes under site shift. This study fills that gap using the DCLDE 2027 dataset, builds a reusable benchmark with deployment-grouped splits, hidden classes, and a uniform evaluation pipeline, and evaluates four encoder types through the same pipeline. The benchmark is a contribution independent of whether the disentangled encoder outperforms baselines.

---

## II. Research Proposal and Hypotheses

### A. Research Question

Does a self-supervised encoder trained to separate *what made a sound* (biology) from *how it was recorded* (site, hydrophone, gain) detect **unknown** marine sounds, and hold up at **unseen sites**, better than (a) Google's Perch 2.0 and (b) a plain single-embedding SimCLR encoder?

### B. Hypotheses

Three falsifiable hypotheses motivate the study:

**H1 (leakage):** h_bio will show lower provider-ID leakage than a standard SimCLR embedding. Formally: `provider_leakage(h_bio) < provider_leakage(SimCLR)`.

**H2 (novelty):** h_bio will achieve higher novelty AUROC on hidden classes (KW_OKW, UndBio) at the unseen provider (UAF_NGOS). Formally: `novelty_auroc_near(h_bio) > novelty_auroc_near(SimCLR)`.

**H3 (site head):** h_site will encode provider identity more strongly than h_bio. Formally: `provider_leakage(h_site) > provider_leakage(h_bio)`.

**Current status (corrected biosite_v3 eval):**

- **H1: Not supported.** h_bio leakage (0.990) > SimCLR (0.798) ≈ supervised (0.977). The bio head encodes site identity more strongly than SimCLR.
- **H2: Not supported.** h_bio near-AUROC (0.542) < SimCLR (0.637) and h_bio far-AUROC (0.465) is below chance.
- **H3: Partially supported.** h_site leakage (0.993) > h_bio (0.990). The difference is marginal — both heads encode site identity extremely strongly.

### C. Expected Contributions

Regardless of whether H2 is confirmed:

1. The first evaluation of disentangled SSL on killer whale novelty detection under site shift.
2. A reusable benchmark on DCLDE 2027 with deployment-grouped splits, hidden classes, and uniform evaluation pipeline.
3. Empirical comparison of Perch 2.0, supervised, SimCLR, and two-head disentangled encoders on the same dataset with the same metrics.
4. An honest analysis of why disentanglement failed and a path forward.

---

## III. Methods

### A. Dataset

**DCLDE 2027 Killer Whale Dataset** [8] (NOAA NCEI, DOI 10.25921/15ey-mh50).

207,574 bounding-box annotations from 10 providers. Shared bandwidth: **8 kHz** (set by DFO_CRP at 16 kHz sample rate; DFO_CRP provides 76% of raw annotations). All audio resampled to 32 kHz.

**Hidden classes (never in training):**
- KW_OKW (Offshore killer whale) — "near" OOD, acoustically similar to Resident KW
- UndBio (Undetermined biological) — "far" OOD, acoustically dissimilar

**Held-out provider (never in training):** UAF_NGOS

### B. Window Construction and Splits

Each annotated event is centered in a **5-second window**. After splitting, `data/processed/windows.parquet` contains **87,291 rows**. Splits are **grouped by deployment** to prevent leakage [10]. Any deployment containing hidden-class or held-out-provider windows is forced entirely to test. Background windows (1,536) are sampled exclusively from SIMRES, the sole exhaustively annotated provider.

<p class="table-caption">TABLE I: Window counts by split.</p>

| Split | Windows | Deployments |
|---|---|---|
| train | 40,171 | 390 |
| val | 8,677 | 84 |
| test | 38,443 | 387 |

### C. Feature Extraction

Pre-cached **log-mel spectrograms**: 128 bins × 500 frames (5 s), f_max = 8,000 Hz, n_fft = 1,024, hop = 320 (10 ms), stored in sharded `.npz` files. Perch 2.0 [12] operates directly on raw 32 kHz waveforms (5 s = 160,000 samples) and computes its own internal spectrogram.

### D. Model Architecture

**Shared encoder:** ResNet18 (timm, random init, 1-channel input) → 512-dim embedding.

**BioSite heads:**

```
ResNet18 → BN1d(512) → split
  h_bio  = z[:, :256] → ProjectionHead(256→512→128)
  h_site = z[:, 256:] → ProjectionHead(256→512→128)
```

**SimCLR:** same ResNet18 → single ProjectionHead(512→512→128). **Perch 2.0 [12]:** fixed 1,536-dim embeddings (no fine-tuning).

### E. Data Augmentation and Positive-Pair Rules

Augmentations are applied in the spectrogram domain: (1) per-bin gain ±12 dB; (2) random EQ ±12 dB smooth frequency-band amplitude envelope; (3) SpecAugment — 2 time-axis masks, 1 frequency-axis mask. No pitch shift (frequency is a species cue).

<p class="table-caption">TABLE II: Contrastive positive-pair rules per head.</p>

| Head | Positive pair | Learns |
|---|---|---|
| h_bio / SimCLR [3] | Same window, two **independent** augmentation seeds | Acoustic content invariant to recording conditions |
| h_site | Two **different** windows from the **same deployment**, shared augmentation seed | Recording-condition characteristics |

### F. Training Hyperparameters

<p class="table-caption">TABLE III: Training configuration per encoder.</p>

| Setting | Supervised | SimCLR [3] | BioSite |
|---|---|---|---|
| Batch size | 128 | 256 | 64 |
| Epochs | 30 | 150 | 150 |
| Temperature | — | 0.5 | 0.2 |
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 3e-4 | 1e-3 | 1e-3 |
| Seed | 0 | 0 | 0 |

Hardware: Apple M5 Pro (MPS, 24 GB) for local runs; RunPod A100 for canonical SimCLR and BioSite runs; Colab T4 for Perch (JAX/TF has no MPS support).

### G. Evaluation Protocol

All five encoders pass through `src/dislib/eval/run_eval.py` with `configs/eval.yaml`. **kNN novelty score [11]:** mean distance to k=20 nearest training-known-class neighbours. Metrics: `novelty_auroc_near/far` (AUROC against KW_OKW and UndBio), `fpr_at_95tpr`, `heldout_provider_f1`, `provider_leakage`, `species_from_site`, `cluster_purity`, `discovery_curve_auc`. Bootstrap 95% CIs: n=1,000, seed=42.

---

## IV. Results and Analysis

*All numbers from `paper/results/canonical.csv`.*

### A. Main Results

<p class="table-caption">TABLE IV: Main results on the DCLDE 2027 test set (38,443 windows). Bold = best in column. Bootstrap 95% CIs in parentheses.</p>

| Model | Near-AUROC (95% CI) | Far-AUROC (95% CI) | FPR@95 | Prov. leak | Sp./site |
|---|---|---|---|---|---|
| Perch [12] | 0.556 (0.542–0.569) | **0.627** (0.620–0.634) | 0.823 | 0.710 | 0.536 |
| Supervised | 0.628 (0.615–0.643) | 0.483 (0.476–0.490) | 0.942 | 0.977 | 0.782 |
| SimCLR ep150† | **0.637** (0.626–0.649) | 0.547 (0.540–0.553) | 0.865 | 0.798 | 0.521 |
| BioSite h_bio‡ | 0.542 (0.529–0.556) | 0.465 (0.459–0.472) | 0.932 | 0.990 | 0.775 |
| BioSite h_site‡ | 0.580 (0.568–0.594) | 0.543 (0.537–0.550) | 0.896 | 0.993 | 0.773 |

†C-003 epoch-seed bug present; treat as preliminary. ‡biosite_v3 (corrected saga solver); prior h_bio leakage 0.724 was invalid (lbfgs non-convergence).

### B. Novelty Detection

SimCLR achieves the highest near-AUROC (0.637); Perch achieves the highest far-AUROC (0.627). h_site achieves the best near-AUROC of trained models (0.580). h_bio far-AUROC (0.465) is **below chance** — the bio head actively harms far-OOD detection. All models except h_bio have FPR at 95% TPR between 0.82 and 0.94, confirming that novelty detection on this dataset is a hard open problem regardless of encoder type.

### C. Hypothesis Outcomes

**H1 (not supported):** h_bio provider leakage (0.990) is higher than SimCLR (0.798) and matches supervised (0.977). The previous provisional finding was an artifact of the lbfgs solver stalling before convergence. With the corrected saga solver, H1 is not supported.

**H2 (not supported):** h_bio near-AUROC (0.542) < SimCLR (0.637) and h_bio far-AUROC (0.465) is below chance. The bio head encodes site-discriminative features as strongly as species features, so kNN distances are dominated by site variation rather than novelty.

**H3 (partially supported):** h_site provider leakage (0.993) > h_bio (0.990). The difference is marginal — both heads encode site identity extremely strongly, confirming disentanglement failed in both directions.

### D. Leakage Analysis

h_bio leakage (0.990) is the highest of all models including supervised (0.977). Without explicit site-suppression regularization, the bio head freely encodes provider-discriminative spectral features. Perch has the lowest leakage (0.710), consistent with its generalized pretraining across taxa. h_site leakage (0.993) confirms the site head encodes recording-provider identity as intended.

### E. Held-Out Provider Generalization

All models achieve very low F1 on UAF_NGOS: Supervised 0.001, SimCLR 0.004, h_bio 0.082, h_site 0.022. The proximate cause is that UAF_NGOS contains KW_SAR (Southern Alaska Resident), absent from training. The held-out F1 metric is confounded by unseen-label failure, not only domain shift.

### F. Cluster Purity

HDBSCAN cluster purity = 1.0 for KW_OKW and UndBio across all five models. This is not discriminating — HDBSCAN finds at most one cluster per hidden class at current parameter settings, trivially giving 1.0 purity. SimCLR achieves the best discovery AUC (0.654 for KW_OKW, 0.567 for UndBio). Perch achieves 0.590 for UndBio, consistent with its strong far-AUROC.

---

## V. Discussion

### A. Why h_bio Failed

The corrected biosite_v3 evaluation changes the diagnosis from "collapse" to "disentanglement failure." The biosite_v3 checkpoint shows embedding_std = 0.897, comparable to the supervised baseline — collapse is not the primary failure mode.

The actual failure is **disentanglement**: h_bio encodes provider identity (leakage=0.990) as strongly as a fully supervised encoder. Three contributing factors:

1. **No explicit site-suppression.** NT-Xent alone does not penalize site encoding in h_bio. Without a gradient reversal layer [4], adversarial provider-label loss, or VICReg cross-covariance penalty [2] between h_bio and h_site, the bio head is free to encode site-discriminative features that are also contrastively useful.

2. **Provider-correlated biology.** In DCLDE 2027, different providers record different whale populations at different sites; site and species are strongly confounded. Even with ideal augmentation, the bio NT-Xent objective cannot cleanly separate them without an explicit decorrelation term.

3. **Batch asymmetry (C-008).** SimCLR used batch=256; BioSite used batch=64. This may partially explain why SimCLR (0.798 leakage) suppresses site better than h_bio (0.990): larger batches provide stronger contrastive gradients.

### B. What the Results Do Support

1. **h_site encodes site identity** (leakage=0.993), confirming the site head operates as designed.
2. **h_site achieves the best trained-model near-AUROC (0.580)**, suggesting richly-encoded spectral structure is useful for novelty detection regardless of its intended purpose.
3. **Perch is a strong far-OOD detector** (far-AUROC=0.627, lowest leakage=0.710), consistent with its broad multi-taxa pretraining providing natural site-invariance.
4. **SimCLR outperforms supervised on leakage** (0.798 vs 0.977), replicating the PAM-SimCLR finding [1] that contrastive training reduces site-specific overfitting.

### C. Path to a Publishable Result

**(A) Benchmark paper.** The DCLDE 2027 benchmark (frozen splits, hidden classes, uniform eval pipeline) is a reusable contribution independent of h_bio performance. A benchmark paper with Perch, supervised, SimCLR, and BioSite results (after bug fixes and multi-seed runs) is a strong DCLDE 2027 workshop submission.

**(B) Analysis paper.** "Does disentangling recording conditions help novelty detection under site shift? Not in the current implementation, and here is why" — honest negative-result analysis. Negative results are publishable when well-evidenced [1].

---

## VI. Conclusion and Future Work

### A. Conclusion

This study built and evaluated a two-head disentangled self-supervised encoder for marine novelty detection on the DCLDE 2027 killer whale dataset. The core disentanglement hypothesis is not supported in preliminary results: h_bio failed to suppress site identity (leakage=0.990, h_bio far-AUROC=0.465 below chance). What was confirmed: (a) h_site correctly encodes recording-provider identity; (b) Perch 2.0 is a strong far-OOD baseline; (c) all models show high FPR at 95% TPR (0.82–0.94), confirming that marine novelty detection under site shift is a hard unsolved problem; (d) the DCLDE 2027 benchmark is a reusable contribution.

### B. Immediate Next Steps

1. Add gradient reversal layer [4] or cross-covariance decorrelation [2] penalty to h_bio; retrain BioSite at batch=256 (C-005, C-008).
2. Fix SimCLR epoch seed; retrain SimCLR (C-003).
3. Run all models with ≥3 seeds (C-009).
4. Leave-one-provider-out evaluation over ≥3 providers.

### C. Target Venues

- **DCLDE 2027 workshop** (Cornell, August 2027) — benchmark + preliminary results.
- **ICASSP 2028 / JASA / Ecological Informatics** — extended multi-seed results.

---

## References

1. R. Acs, A. Ibrahim, H. Zhuang, and L. M. Chérubin, "PAM-SimCLR: Self-supervised contrastive learning for passive acoustic monitoring," *PLOS Computational Biology*, 2026. DOI: 10.1371/journal.pcbi.1014005
2. A. Bardes, J. Ponce, and Y. LeCun, "VICReg: Variance-invariance-covariance regularization for self-supervised learning," in *Proc. ICLR*, 2022. arXiv: 2105.04906
3. T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, "A simple framework for contrastive learning of visual representations (SimCLR)," in *Proc. ICML*, 2020. arXiv: 2002.05709
4. Y. Ganin *et al.*, "Domain-adversarial training of neural networks," *J. Machine Learning Research*, vol. 17, no. 59, pp. 1–35, 2016.
5. K. Lee, K. Lee, H. Lee, and J. Shin, "A simple unified framework for detecting out-of-distribution samples and adversarial attacks," in *Proc. NeurIPS*, 2018.
6. P. Manocha, Z. Jin, R. Zhang, and A. Finkelstein, "CDPAM: Contrastive learning for perceptual audio similarity," in *Proc. ICASSP*, 2021. arXiv: 2102.05109
7. I. Moummad, R. Serizel, E. Benetos, and N. Farrugia, "ProtoCLR: Prototype-based contrastive learning for few-shot bioacoustic recognition," arXiv: 2409.08589, 2024.
8. K. J. Palmer *et al.*, "A curated collection of killer whale acoustic recordings for detection, classification, and density estimation," *Scientific Data*, vol. 12, no. 1, p. 1137, 2025. DOI: 10.1038/s41597-025-05281-5
9. A. Saeed, D. Grangier, and N. Zeghidour, "Contrastive learning of general-purpose audio representations (COLA)," in *Proc. ICASSP*, 2021. DOI: 10.1109/ICASSP39728.2021.9413528
10. G. Spadon, W. Renaud, and P. Aravindan, "Leakage in passive acoustic monitoring benchmarks," arXiv: 2609.26125, 2026.
11. Y. Sun, Y. Ming, X. Zhu, and Y. Li, "Out-of-distribution detection with deep nearest neighbors," in *Proc. ICML*, 2022. arXiv: 2204.06507
12. B. van Merriënboer *et al.*, "Perch 2.0: A foundation model for bioacoustics," arXiv: 2508.04665, 2025.
13. T. Wang and P. Isola, "Understanding contrastive representation learning through alignment and uniformity on the hypersphere," in *Proc. ICML*, 2020.

---

## Appendix A: Dataset Statistics and Hyperparameters

### A.1 Dataset Overview

<p class="table-caption">TABLE V: DCLDE 2027 dataset summary.</p>

| Field | Value |
|---|---|
| Dataset | DCLDE 2027 Killer Whale Dataset |
| DOI | 10.25921/15ey-mh50 |
| Total annotations | 207,574 bounding-box rows |
| Providers | 10 |
| Locations | 23 |
| Duration | May 2013 – April 2023 (≈10 years) |
| Total audio | ~1.6 TB |
| Shared bandwidth | 8 kHz |
| Total windows (parquet) | 87,291 |
| Train / val / test | 40,171 / 8,677 / 38,443 |
| Hidden-class windows | 10,231 (all in test) |
| Held-out-provider windows | 5,399 UAF_NGOS (all in test) |

### A.2 Per-Provider Summary

<p class="table-caption">TABLE VI: Per-provider window counts, sample rates, and annotation strength.</p>

| Provider | Windows | Train | Test | SR (kHz) | Strength |
|---|---|---|---|---|---|
| DFO_CRP | 51,113 | 20,362 | 25,890 | 16 | weak |
| DFO_WDLP | 6,381 | 4,483 | 603 | 32 | weak |
| JASCO_VFPA | 10,336 | 6,794 | 2,493 | 32 | weak |
| JASCO_VFPA_ONC | 1,459 | 1,005 | 306 | 48 | weak |
| ONC | 1,686 | 362 | 1,187 | 128 | weak |
| OrcaSound | 1,961 | 1,726 | 219 | 44.1 | weak |
| SIMRES | 5,076 | 3,794 | 630 | 96 | **strong** |
| SIO | 2,684 | 1,645 | 520 | 48 | weak |
| SMRUConsulting | 1,196 | 0 | 1,196 | 256 | weak |
| UAF_NGOS | 5,399 | 0 | 5,399 | 48 | weak (held-out) |

### A.3 Compute Log

<p class="table-caption">TABLE VII: Training compute summary.</p>

| Run | Hardware | Wall-clock |
|---|---|---|
| Supervised | M5 Pro MPS | ~2 h |
| BioSite v1 | M5 Pro MPS | ~18 h |
| SimCLR ep150 | RunPod A100 | ~3 h |
| BioSite v2 | RunPod A100 | ~4 h |
| Perch baseline | Colab T4 | ~6 h |

---

## Appendix B: Known Open Issues

### B.1 Blocker Issues

<p class="table-caption">TABLE VIII: Open blocker call-outs; must fix before any submission.</p>

| ID | Issue | Fix |
|---|---|---|
| C-003 | SimCLR epoch seed never updated → same augmented pairs every epoch | Add `train_ds.set_epoch(epoch)` in `s5_train_simclr.py`; retrain |
| C-005 | h_bio disentanglement failed (leakage=0.990, far-AUROC=0.465 < chance) | Add gradient reversal layer [4] or decorrelation penalty [2]; retrain |
| C-008 | Batch asymmetry SimCLR=256 vs BioSite=64 | Retrain BioSite at batch=256 |
| C-009 | Single seed only | Retrain all models ≥3 seeds |
| C-new | Probe solver stall (lbfgs) → corrected to saga | Fixed in biosite_v3; old h_bio leakage 0.724 was invalid |

---

## Appendix C: Further Analysis — Right Whale Upcall Detector (CAP 6415)

*This appendix documents a parallel class project (CAP 6415-001: Computer Vision, Dr. Velibor Adzic) that shares low-level infrastructure (`dislib.data.gcs`, `dislib.audio.io`, `dislib.audio.features`) with the DIS research. It is included because the VLM zero-shot / fine-tuning angle (Grounding DINO) is directly relevant to the question of whether foundation models with no bioacoustic training can transfer to spectrogram-based detection — analogous to Perch transferring from birds to killer whale hydrophone recordings.*

### C.1 Project Overview

**Goal:** Bounding-box detection of North Atlantic right whale upcalls on spectrograms. Benchmarks five detector families by mAP@50, then tests the best model at FP32/FP16/INT8 with TensorRT for on-buoy edge deployment. **Dataset:** DCLDE 2013 [14] (NOAA NCEI, DOI 10.25921/zaea-1s39), Stellwagen Bank.

### C.2 Benchmark Results

<p class="table-caption">TABLE IX: Right whale upcall detector benchmark on the 4,154-tile test set.</p>

| Model | Family | mAP@50 | mAP@50:95 | Recall | Epochs |
|---|---|---|---|---|---|
| Classical | No-learning | 0.015 | 0.015 | 0.021 | — |
| YOLOv8n | One-stage CNN | 0.630 | **0.437** | 0.612 | 30 |
| **Faster R-CNN** | Two-stage CNN | **0.656** | 0.336 | **0.940** | 10 |
| RT-DETR | Transformer | 0.607 | 0.270 | 0.631 | 16/30 |
| GDINO (zero-shot) | VLM | 0.0002 | 0.0002 | 0.007 | — |
| GDINO (fine-tuned) | VLM | 0.579 | 0.225 | 0.897 | 2 |

**Relevance to DIS:** The zero-shot VLM result (mAP=0.0002) independently confirms that foundation models pretrained on natural images do not transfer to spectrogram imagery without fine-tuning. The domain gap between natural-image and time-frequency representations is complete — analogous to Perch (pretrained on aerial bird recordings) needing bioacoustic pretraining to achieve 0.627 far-AUROC. The fine-tuned GDINO result (0.579 at 2 epochs) shows the gap is bridgeable with minimal task-specific gradient steps.

### C.3 TensorRT Benchmarks

<p class="table-caption">TABLE X: TensorRT latency benchmarks for RT-DETR on NVIDIA A100 80 GB.</p>

| Precision | mAP@50 | Latency mean (ms) | Real-time factor |
|---|---|---|---|
| PyTorch | 0.281 | 24.95 | 400× |
| TRT FP32 | 0.281 | 3.21 | 3,110× |
| **TRT FP16** | **0.281** | **2.43** | **4,113×** |
| TRT INT8 | 0.271 | 2.42 | 4,132× |

TRT FP16 is the recommended edge-deployment precision: 10.3× speedup over PyTorch with no mAP loss. Full report: `paper/cv-report/cv_report.pdf`.

---

14. NOAA National Centers for Environmental Information, "DCLDE 2013 Workshop Challenge Dataset," 2013. DOI:10.25921/zaea-1s39
