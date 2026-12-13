---
marp: true
theme: default
paginate: true
style: |
  section {
    font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    font-size: 22px;
  }
  h1 { font-size: 36px; color: #1a1a2e; }
  h2 { font-size: 28px; color: #16213e; }
  .callout { background: #fff3cd; border-left: 4px solid #ffc107;
             padding: 8px 12px; margin: 8px 0; font-size: 18px; }
  table { font-size: 17px; }
---

# Disentangled SSL for Marine Novelty Detection

**Does separating biology from recording conditions improve detection of unknown killer whale sounds?**

Sarthak Hans · Advisor: Prof. Ali K. Ibrahim · FAU M.S. AI
December 2026 — Progress meeting

---

## The problem: more audio than anyone can review

- DCLDE 2027 dataset: **1.6 TB**, **207,574** bounding-box annotations, 10 providers, 23 locations
- Annotation rate cannot keep up with hydrophone deployment rate
- Classifiers only recognise **known** call types — rare and unknown sounds are missed
- **Novelty detection** is the right task: flag recordings that don't resemble anything in training

> Goal: flag unknown sounds reliably, even at **deployment sites the model has never seen**

---

## Why site generalisation is the hard part

- Hydrophone sensitivity, ambient noise, and gain vary widely across deployments
- The same killer whale call sounds different at different sites
- A naive detector learns site artifacts → flags cross-site variation as "novel" → false alarms
- Existing SSL work (PAM-SimCLR, Ibrahim et al. 2026) does not model this effect

**Hypothesis:** explicitly disentangling *what made the sound* from *how it was recorded*
should produce a novelty detector that is more robust to unseen sites.

---

## The method: CDPAM adapted to PAM

One shared **ResNet18** encoder, output split into two heads:

| Head | Positive pair rule | Learns |
|---|---|---|
| **h_bio** (256 dim) | Same window, 2 independent augmentations | What made the sound |
| **h_site** (256 dim) | 2 different windows, same deployment | How it was recorded |

Both trained with **NT-Xent** contrastive loss.
Adapted from CDPAM (Manocha et al., 2021) — content vs perceptual-quality heads for audio quality assessment.

---

## Dataset: DCLDE 2027

| Attribute | Value |
|---|---|
| Annotations | 207,574 bounding boxes |
| Providers | 10 (DFO_CRP, SIMRES, UAF_NGOS, …) |
| Locations | 23 |
| Shared bandwidth | **8 kHz** (DFO_CRP records at 16 kHz; is 76% of data) |
| Hidden classes | **KW_OKW** (offshore KW, "near"), **UndBio** ("far") |
| Held-out provider | **UAF_NGOS** (never in training) |
| Total windows | 70,013 × 5 s |

Deployment-grouped splits — neighbouring windows are near-duplicates.

---

## Evaluation protocol

**Primary:** kNN-distance novelty score (k=20) → AUROC distinguishing hidden vs known test windows
- `novelty_auroc_near` — KW_OKW (same ecotype family as training classes)
- `novelty_auroc_far` — UndBio (biologically unrelated)

**Disentanglement checks:**
- `provider_leakage` — linear probe accuracy predicting provider from embedding (lower = better for h_bio)
- `species_from_site` — species probe accuracy from h_site (lower = better) ⚠ _not yet computed_

**Baselines:** Perch 2.0 (1536-dim), supervised ResNet18, SimCLR (single embedding)

---

## Current results *(preliminary — see caveats on next slide)*

| Model | near-AUROC | far-AUROC | Provider leakage |
|---|---|---|---|
| Supervised | 0.663 | 0.539 | 0.977 |
| **SimCLR ep150** | **0.637** | 0.547 | 0.798 |
| Perch 2.0 | 0.556 | **0.627** | 0.710 |
| BioSite h_bio (last.pt) | 0.564 | 0.577 | 0.724 |
| BioSite h_site (last.pt) | 0.588 | 0.587 | 0.951 |

h_bio does not yet beat SimCLR. h_site leakage is high (expected by design).
Adjusted h_bio leakage ≈ 38% above chance vs h_site ≈ 82% — disentanglement is partial.

---

## Known issues with current results (blockers)

<div class="callout">⛔ <b>BLOCKER C-002:</b> AUROC inflated — eval neg_mask includes ~4,940 held-out provider rows as "known class" negatives. Fix: one line. All AUROCs will drop after fix.</div>

<div class="callout">⛔ <b>BLOCKER C-003:</b> SimCLR trained on identical augmentations every epoch — <code>dataset.set_epoch()</code> never called. SimCLR results invalid; needs retrain.</div>

<div class="callout">⛔ <b>BLOCKER C-004:</b> <code>species_from_site</code> never computed — function exists but not wired in eval. Core disentanglement metric missing.</div>

<div class="callout">🔶 <b>MAJOR C-005:</b> h_bio near-collapse — 255/256 dims have std &lt; 0.01. Fix: VICReg variance term + retrain.</div>

---

## What's next: fix → retrain → re-evaluate

| Priority | Fix | Effort | Expected impact |
|---|---|---|---|
| P0 | neg_mask OOD fix (C-002) | 1 line + re-eval | All AUROCs corrected |
| P0 | SimCLR epoch seed (C-003) | 1 line + retrain | SimCLR AUROC may change significantly |
| P0 | Wire species_from_site (C-004) | 1 line + re-eval | Disentanglement claim evaluable |
| P0 | VICReg + retrain BioSite (C-005) | ~8 GPU-hours | h_bio collapse fixed |
| P1 | BioSite batch=256 (C-008) | retrain on GPU | Fair comparison with SimCLR |
| P2 | ≥3 seeds (C-009) | ~24 GPU-hours | CIs for all results |

---

## Questions for Prof. Ibrahim

1. **Framing:** given that h_bio currently does not beat SimCLR, should the paper be (a) a method paper pending the VICReg fix, (b) an honest analysis/negative-result paper, or (c) a benchmark paper releasing the evaluation suite? Combination?

2. **Authorship:** are you a co-author on the paper? On the DCLDE abstract?

3. **DIS report deadline:** when do you need the full package? This affects whether we wait for clean 3-seed results or submit with current numbers + caveats.

4. **Venue:** DCLDE 2027 is the natural fit. ICASSP 2028 deadline is ~September 2027. Do you have a preference?

5. **Compute budget:** running ≥3 seeds × all models needs ~40 GPU-hours on RunPod (~$20–40). Is that approved?

---

## Timeline (proposed)

| Milestone | Target |
|---|---|
| Fix C-002, C-003, C-004 (1-line fixes + re-eval) | This week |
| VICReg retrain + BioSite batch=256 | Next 2 weeks |
| Multi-seed runs (≥3) | Following week |
| Phase 3 framing decision | After clean results |
| Paper draft (methods + results) | Jan 2027 |
| DCLDE abstract submission | When call opens (est. Feb 2027) |
| Full professor package | Feb 2027 |

---

## Appendix: Checkpoint and result provenance

| Model | Run dir | Commit | Checkpoint |
|---|---|---|---|
| Supervised | 20261206_214540_supervised | ba0648e | best.pt (ep~30) |
| SimCLR ep150 | 20261212_185007_simclr | 69099ed | best.pt (ep~150) |
| BioSite v1 last | 20261209_004450_biosite | 56849ef | last.pt (ep 150) |

All runs: seed=0, ResNet18, AdamW, cosine LR. Single seed — no CIs across training runs.

---

*Build with: `marp --pdf paper/slides/advisor_deck.md -o paper/slides/advisor_deck.pdf`*
*Requires: `npm install -g @marp-team/marp-cli`*
