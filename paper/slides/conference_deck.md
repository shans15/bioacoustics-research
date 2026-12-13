---
marp: true
theme: default
paginate: true
style: |
  section { font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; font-size: 22px; }
  h1 { font-size: 34px; color: #1a1a2e; }
  h2 { font-size: 26px; color: #16213e; }
  table { font-size: 17px; }
---

# Disentangled SSL for Marine Novelty Detection

Separating biology from recording conditions in passive acoustic monitoring

**Sarthak Hans, Ali K. Ibrahim**
Florida Atlantic University
DCLDE 2027 · Cornell University · August 2027

---

## Motivation [TBD — 1 slide]

*Content: PAM scale + annotation bottleneck. 1–2 key numbers. The site-shift problem.*

---

## Prior work: PAM-SimCLR and Perch [TBD — 1 slide]

*Content: what PAM-SimCLR showed, what Perch offers, what both leave open (site variation).*

---

## Method: two-head disentangled encoder [TBD — 2 slides]

*Slide 1: Architecture diagram — ResNet18 → split → h_bio / h_site + projection heads.*
*Slide 2: Positive-pair rules table (bio: same window × independent aug; site: same deployment × different windows). Contrast with CDPAM.*

---

## Dataset: DCLDE 2027 [TBD — 1 slide]

*Content: provider map/table, hidden classes, held-out provider, 8 kHz choice.*
*Use figure from Phase 7 (provider map) once generated.*

---

## Evaluation protocol [TBD — 1 slide]

*Content: kNN-distance AUROC near/far, provider leakage, species-from-site, benchmark design.*

---

## Results: novelty detection [TBD — 1 slide]

*Content: main results table (models × near/far AUROC ± CI). Fill after Phase 13.*
*[TBD — after Phase 13: canonical.csv with ≥3 seeds]*

---

## Results: disentanglement [TBD — 1 slide]

*Content: provider leakage vs species-from-site for h_bio and h_site vs baselines.*
*[TBD — after species_from_site is computed (C-004 fix)]*

---

## Results: discovery curve [TBD — 1 slide]

*Content: discovery curve figure (Phase 7 script). How quickly are hidden classes found?*
*[TBD — after Phase 7 figures]*

---

## Limitations and future work [TBD — 1 slide]

*Content: single site held out → need LOPO; waveform-domain augmentation; Mahalanobis.*
*Derive from paper Limitations & conclusion section (Phase 6).*

---

## Conclusion [TBD — 1 slide]

*Content: one-sentence contribution; benchmark release; code/splits available.*

---

## Benchmark release

- Deployment-grouped train/val/test splits: `data/processed/windows.parquet`
- Code: github.com/[TBD]
- Trained encoders: Hugging Face [TBD]
- Dataset: GCS `gs://noaa-passive-bioacoustic/dclde/2027/` (anonymous access)
  DOI: 10.25921/15ey-mh50

---

*All [TBD] slides to be filled after Phase 13 (clean results) and Phase 7 (figures).*
*Build: `marp --pdf paper/slides/conference_deck.md -o paper/slides/conference_deck.pdf`*
