# Research Proposal

## Disentangled Self-Supervised Representations for Marine Novelty Detection

**Author:** Sarthak Hans  
**Advisor:** Prof. Ali K. Ibrahim  
**Institution:** Florida Atlantic University, Department of Electrical Engineering and Computer Science  
**Course:** DIS (Directed Independent Study)  
**Date:** December 2026

---

## 1. Motivation

Passive acoustic monitoring (PAM) uses continuously recording hydrophones to survey marine
soundscapes at scales far exceeding what biologists can review manually. A single deployment
may accumulate thousands of hours of audio per month; arrays covering a region can produce
terabytes per year. The annotation bottleneck is not simply a productivity problem. Classifiers
built from labelled examples of *known* sounds cannot flag *unknown* ones. A hydrophone will
occasionally capture a species new to the survey area, an unusual call type, or a sound
source outside the training distribution. Standard classifiers assign such recordings high
confidence for the nearest known class rather than flagging them as anomalies. This is the
problem of *novelty detection*: distinguishing genuinely anomalous sounds from known ones,
without labels for the anomalous class.

The specific obstacle this study targets is *recorder and site shift*. Recordings in a PAM
archive come from different hydrophones, deployed at different depths, with different gain
settings, different ambient noise profiles, and different sampling rates. A model trained at
one site learns, in part, that site's spectral signature. When evaluated at a new site, what
was confidently a known class can appear novel simply because the recording conditions are
unfamiliar. Conversely, a genuinely novel species may be suppressed if its calls happen to
match the new site's noise characteristics. The confound between "this sounds novel because
it is a new species" and "this sounds novel because it was recorded at a new site" is the
central unsolved problem this research attacks.

---

## 2. Background

**CDPAM (Manocha et al., 2021).** The direct methodological ancestor of this work,
CDPAM learns audio embeddings by splitting the encoder output into a *content* subspace
and an *acoustic conditions* subspace, each trained with a different contrastive objective
on label-free audio pairs. The content/acoustic split maps directly onto the biology/site
split in this study. The key difference is that CDPAM was designed for perceptual audio
similarity and uses human judgments at fine-tuning; this study applies the same multi-
objective contrastive structure to PAM novelty detection, using deployment identity — a
free piece of recording metadata — as the site signal instead of human annotations.

**PAM-SimCLR (Acs, Ibrahim, Zhuang, and Chérubin, 2026).** The most directly related
prior bioacoustic SSL work applies contrastive learning to passive acoustic monitoring of
Caribbean reef fish spawning sites. Using a multi-positive teacher-student contrastive
framework, the method produces more coherent acoustic clusters than classical cepstral
features, VAEs, and vanilla SimCLR, and identifies recurring signatures across geographic
sites. What it does not address is whether recording-condition variation is modelled
*explicitly* or simply absorbed into the representation alongside biological variation. It
also does not evaluate against bioacoustic foundation models such as Perch 2.0.

**Perch 2.0 (van Merriënboer et al., 2025).** A large-scale bioacoustic foundation model
pretrained on a large corpus of annotated bird, mammal, and amphibian recordings. Its
1,536-dimensional embeddings achieve strong performance on bioacoustic benchmarks and
transfer to marine sounds despite minimal marine content in pretraining. As a fixed
pretrained model, however, Perch cannot adapt its embeddings to site-specific recording
conditions, and its representations conflate biological content with recording artefacts.

The research gap is the intersection of these three bodies of work: no prior study has
(a) explicitly modelled recorder/site variation using contrastive disentanglement in a
PAM setting, (b) evaluated the resulting representations against Perch 2.0 and SimCLR
under a rigorous leave-provider-out novelty detection protocol, or (c) tested whether
disentanglement reduces the site-novelty / class-novelty confusion on the DCLDE 2027
killer whale dataset.

---

## 3. Research Question

Does a self-supervised encoder trained to separate *what made a sound* (biology) from
*how it was recorded* (site, hydrophone, gain) detect unknown marine sounds, and hold
up at unseen sites, better than Google's Perch 2.0 and a plain single-embedding SimCLR
encoder?

---

## 4. Hypotheses

**H1 — Lower provider-ID leakage in h_bio.**  
A linear probe trained to predict provider identity from h_bio will achieve lower
accuracy than the same probe applied to a standard SimCLR embedding. This would indicate
that the biology head has discarded site-specific spectral characteristics.

**H2 — Higher novelty AUROC on hidden classes at the held-out provider.**  
h_bio will achieve higher AUROC on hidden-class novelty detection (KW_OKW near-OOD;
UndBio far-OOD) in the held-out provider test set (UAF_NGOS) than either Perch 2.0 or
a SimCLR encoder, after controlling for batch size and other training confounds.

**H3 — h_site encodes provider identity better than h_bio.**  
A linear probe predicting provider identity will achieve higher accuracy from h_site than
from h_bio, confirming that the site head has specialised for recording-condition cues
while the biology head has suppressed them. If H3 holds but H2 does not, the
disentanglement objective is working but is insufficient for novelty detection improvement.

These hypotheses are falsifiable: H1 and H3 require comparing linear-probe accuracies;
H2 requires comparing AUROC values with bootstrap confidence intervals across at least
three random seeds. The null hypothesis for H2 — that disentanglement does not improve
novelty AUROC over SimCLR — is an informative result if confirmed, motivating a negative-
result framing (see Section 6).

---

## 5. Methodology Overview

### 5.1 Dataset

The study uses the DCLDE 2027 killer whale dataset [Palmer et al., 2025], a publicly
available passive acoustic corpus from NOAA NCEI (DOI 10.25921/15ey-mh50). It comprises
207,574 bounding-box annotations from 10 providers spanning 23 northeast Pacific locations,
covering approximately ten years (May 2013 to April 2023) and 1.6 TB of audio. Sampling
rates range from 16 to 256 kHz across providers.

A frozen window table of 87,291 five-second windows was constructed and is not modified
after creation. Provider DFO\_CRP contributes 76% of annotations and records at 16 kHz
(8 kHz usable), which determined the shared low-pass bandwidth of 8 kHz — retaining all
providers while preserving the main killer whale call energy (< 8 kHz for pulsed calls).

**Splits** are grouped by deployment, never by window, to prevent leakage from correlated
neighbouring windows (40,171 train / 8,677 val / 38,443 test). Two classes are withheld
from training entirely:
- *KW\_OKW* (Offshore killer whale, the *near*-OOD class): acoustically similar to Resident
  calls, testing fine-grained novelty detection.
- *UndBio* (undetermined biological sound, the *far*-OOD class): acoustically dissimilar to
  all labelled classes, testing coarse novelty detection.

Provider *UAF\_NGOS* is withheld from training entirely as the held-out provider. Any
window from UAF\_NGOS is excluded from training but included in the test set, allowing
measurement of cross-site generalisation independently of class novelty.

**Table 1.** Provider summary (10 providers; sample rates and annotation totals from
`configs/data.yaml` and stage-1 exploration).

| Provider | Annotations | Sample rate (kHz) | Annotation type |
|---|---|---|---|
| DFO_CRP | ~158k (76%) | 16 | Detector-driven (weak) |
| DFO_WDLP | ~8k | 32 | Detector-driven (weak) |
| JASCO_VFPA | ~4k | 32 | Detector-driven (weak) |
| JASCO_VFPA_ONC | ~4k | 48 | Detector-driven (weak) |
| ONC | ~1k | 128 | Detector-driven (weak) |
| OrcaSound | ~1k | 44.1 | Detector-driven (weak) |
| SIMRES | ~18k | 96 | Exhaustive (strong) |
| SIO | ~3k | 48 | Detector-driven (weak) |
| SMRUConsulting | ~5k | 256 | Detector-driven (weak) |
| UAF_NGOS | ~5k (held-out) | 48 | Detector-driven (weak) |

Background windows are sampled only from SIMRES (the sole exhaustively annotated
provider), to avoid false negatives in unlabelled stretches of weakly annotated providers.

### 5.2 Model Architecture

The encoder is a ResNet18 (timm pretrained=False, 1-channel input) producing a
512-dimensional embedding. This output is split into two 256-dimensional subspaces, each
followed by an independent ProjectionHead (Linear 512→128 with ReLU and LayerNorm):
- **h_bio** (biology head, 256 dim): trained by the biology contrastive objective.
- **h_site** (site head, 256 dim): trained by the site contrastive objective.

The two heads are trained jointly; the split is enforced by routing gradient only to the
corresponding projection head.

### 5.3 Positive-Pair Rules

The disentanglement is induced entirely through the choice of positive pairs:

| Head | Positive pair | What it learns |
|---|---|---|
| h_bio | Same 5-s window, two independent augmentations | Acoustic content, invariant to channel conditions |
| h_site | Two different events from the same deployment, same augmentation seed | Recording-condition signature shared by events at the same site |

Both heads use NT-Xent (normalised temperature-scaled cross-entropy) loss with
temperature τ = 0.5. An optional cross-covariance decorrelation penalty between h_bio
and h_site was included in the codebase but disabled for all current runs.

Augmentations applied: per-mel-bin gain (±12 dB), EQ tilt (±12 dB), SpecAugment
(2 time masks, 1 frequency mask). Note: waveform-domain foreign-noise mixing was
implemented but disabled; this is a known deviation from the design spec.

### 5.4 Baselines

| Baseline | Description |
|---|---|
| Perch 2.0 | Google's pretrained bioacoustic foundation model; 1,536-d embedding; run on Colab (JAX/TF) |
| Supervised ResNet18 | Same encoder, trained with cross-entropy on the 7 seen-class labels |
| SimCLR ResNet18 | Standard single-head contrastive encoder; same architecture as bio/site backbone |

All baselines are evaluated with the same pipeline as the disentangled encoder.

### 5.5 Evaluation Protocol

The evaluation pipeline (`src/dislib/eval/run_eval.py`) takes any embeddings file whose
rows align with the frozen window table and returns all metrics:

- **Novelty AUROC near/far**: k-nearest-neighbour (k=20) distance from test embeddings to
  the train-set known-class centroid cloud; AUROC computed with hidden-class windows as
  positives and non-hidden, non-heldout-provider test windows as negatives.
- **FPR@95TPR**: false-positive rate at 95% true-positive rate on the same score.
- **provider\_leakage**: linear probe accuracy predicting provider identity from the
  embedding (lower is better for h_bio; a measure of residual site information).
- **heldout\_provider\_f1**: macro-F1 of a linear probe trained on train-set rows,
  evaluated on UAF\_NGOS test rows (cross-site generalisation of species discrimination).
- **species\_from\_site**: species probe accuracy from h\_site (lower is better; confirms
  that the site head did not accidentally encode biology).
- **cluster\_purity**: HDBSCAN clustering of top-novelty test windows; purity per hidden
  class.

Baselines receive per-deployment mean subtraction as a site correction to level the
comparison.

---

## 6. Expected Contributions

The contributions are stated in order of certainty, from most to least dependent on the
experimental outcome.

**C1 (benchmark, independent of results):** A publicly releasable, leave-provider-out
novelty detection benchmark on DCLDE 2027 — a frozen window table with deployment-
grouped splits, hidden classes, and a held-out provider — together with a unified
evaluation pipeline accepting any embeddings file. This benchmark is a reusable
contribution regardless of which model performs best.

**C2 (empirical comparison, independent of which model wins):** A systematic comparison
of Perch 2.0, supervised ResNet18, SimCLR, and the disentangled bio/site encoder on
marine novelty detection, all run through the same evaluation protocol with bootstrap
confidence intervals. No prior work compares Perch to self-supervised alternatives on
killer whale OOD detection.

**C3a (positive result, if H2 holds):** Evidence that explicitly disentangling biological
content from recording conditions in a contrastive SSL encoder improves novelty detection
under site shift in PAM, motivating this design choice for future monitoring systems.

**C3b (negative result, if H2 does not hold):** Evidence that the disentanglement
objective as implemented does not reliably improve novelty AUROC over a plain SimCLR
encoder, with analysis of why (embedding collapse, batch-size confound, single-seed
variance, or a genuine null effect). This is a publishable finding — it closes an open
question and informs the field's choice of training objectives.

The most likely outcome given current preliminary results (SimCLR near-AUROC 0.637 vs
h_bio 0.564, single seed, pre-bug-fix) is a mix of C1, C2, and C3b — the benchmark and
comparison are strong contributions, and an honest analysis of why disentanglement did or
did not help is scientifically more valuable than a marginal positive result.

> [!NOTE] Preliminary results caveat
> All numbers above are from a single seed (seed=0) with known bugs:
> (a) C-003: SimCLR epoch-seed never updated, inflating training efficiency;
> (b) C-005: h_bio collapse (255/256 embedding dims near-zero), which suppresses the
>     biology head's discriminative power and likely explains the AUROC gap;
> (c) C-002: OOD contamination in the novelty negative set, inflating all AUROCs.
> No claims are made from these numbers until the bugs are fixed and experiments rerun
> with ≥ 3 seeds. See CALLOUTS.md and STATE.md for full details.

---

## 7. Timeline

| Milestone | Target | Status |
|---|---|---|
| Fix C-003 (epoch seed in s5\_train\_simclr.py) | Dec 2026 | Open |
| Fix C-005 (add VICReg variance term to s7\_train\_biosite.py) | Dec 2026 | Open |
| Retrain SimCLR (bug-fixed, 1 seed) | Jan 2027 | Pending |
| Retrain BioSite (bug-fixed, 1 seed, batch=256) | Jan 2027 | Pending |
| Canonical evaluation (Phase 2) | Jan 2027 | Pending |
| Confirm or update claims/framing (Phase 3) | Feb 2027 | Pending |
| Multi-seed runs (×3 each, budget ~$36) | Feb–Mar 2027 | Pending |
| Leave-one-provider-out extension (optional) | Mar 2027 | Pending |
| Phase 6 manuscript writing | Mar–Apr 2027 | Pending |
| Phase 8 internal review | Apr 2027 | Pending |
| DCLDE 2027 abstract submission (deadline TBD) | TBD | Abstract drafted |
| ICASSP 2028 submission (deadline ~Sept 2027) | Sept 2027 | In progress |

The critical path is: bug fixes → retrains → canonical evaluation → framing decision →
manuscript. Total estimated GPU cost for the full experiment set: ~$75 (see
`paper/repro/COMPUTE.md`).

---

## References

- Acs, R., Ibrahim, A., Zhuang, H., & Chérubin, L.M. (2026). PLOS Computational Biology.
  DOI: 10.1371/journal.pcbi.1014005
- Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). NeurIPS. arXiv: 2006.11477
- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). ICML. arXiv: 2002.05709
- Manocha, P., Jin, Z., Zhang, R., & Finkelstein, A. (2021). ICASSP 2021. arXiv: 2102.05109
- Palmer, K.J. et al. (2025). Scientific Data 12(1):1137. DOI: 10.1038/s41597-025-05281-5
- van Merriënboer, B. et al. (2025). arXiv: 2508.04665
- Wang, T. & Isola, P. (2020). ICML. arXiv: 2005.10242
