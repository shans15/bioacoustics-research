# DCLDE 2027 Workshop Abstract (draft)

**Title:** Disentangled Self-Supervised Learning for Marine Novelty Detection:
Separating Biology from Recording Conditions in Passive Acoustic Monitoring

**Authors:** Sarthak Hans, Ali K. Ibrahim
**Affiliation:** Florida Atlantic University
**Target venue:** Detection and Classification of Marine Mammal Sounds (DCLDE) 2027,
Cornell University, Ithaca, NY, Aug 2–6, 2027

---

> **Note:** Results below are preliminary pending bug fixes to the evaluation pipeline
> (OOD contamination in the novelty negative set; SimCLR epoch-seed bug). Numbers will
> be updated before submission.

---

Passive acoustic monitoring (PAM) generates far more audio data than domain experts
can review. Automated classification handles known call types, but rare and previously
undescribed sounds — precisely the events of greatest scientific interest — are
routinely missed. Novelty detection, the task of flagging recordings that do not
resemble anything in the training set, offers a path forward, but it is undermined by
a confound: hydrophone sensitivity, site ambient noise, and gain settings vary widely
across deployments, causing the same call type to appear acoustically dissimilar at
different sites. A novelty detector that has learned these recorder artifacts will
flag cross-site variation as novel, overwhelming experts with false alarms.

We ask whether a self-supervised encoder trained to *disentangle biology from recording
conditions* can detect unknown marine sounds more reliably, and generalise better to
unseen recording sites, than existing approaches. Our method adapts the CDPAM
two-head contrastive framework (Manocha et al., 2021) to passive acoustic monitoring:
a shared ResNet18 encoder produces two embeddings trained with different positive-pair
rules. The *biology head* (`h_bio`) is trained so that two independently augmented
views of the same window are positive — forcing it to discard recording-condition
variation. The *site head* (`h_site`) is trained so that two different windows from
the same deployment are positive — forcing it to capture what recordings from the same
hydrophone have in common.

We evaluate on the DCLDE 2027 killer whale dataset (Palmer et al., 2025): 207,574
bounding-box annotations across 10 providers and 23 locations, with a shared 8 kHz
bandwidth. We designate two classes as hidden (offshore killer whales, KW_OKW, and
unknown biological sounds, UndBio) and one provider as held out (UAF_NGOS), enforced
by assertions in the data loaders. kNN-distance novelty scores are evaluated by AUROC
against three baselines: Perch 2.0 (Google bird-vocalization-classifier, 1536-dim),
a supervised ResNet18, and a standard single-embedding SimCLR encoder.

Preliminary results (seed=0, single run; under review) show Perch achieves
near-AUROC / far-AUROC of 0.556 / 0.627, supervised 0.663 / 0.539, and SimCLR
(150 epochs, batch=256) 0.637 / 0.547. The bio/site encoder (batch=64, 150 epochs)
yields h_bio near-AUROC of 0.564. The biology head does not yet outperform SimCLR,
consistent with known training limitations: the bio head suffers near-complete
embedding collapse (255/256 dimensions with std < 0.01), and the SimCLR baseline
was inadvertently trained with a fixed augmentation seed. Corrected results with
VICReg variance regularisation and proper augmentation diversity will be presented
at the workshop.

Provider-identity leakage probes show h_bio (adjusted leakage ≈ 38% above chance)
captures substantially less site information than h_site (adjusted leakage ≈ 82%),
confirming the disentanglement is partly functioning despite the collapse. This
benchmark — deployment-grouped splits, two hidden classes at different taxonomic
distances, and a held-out provider — is released as a reusable evaluation suite
for future PAM representation learning work.

**Keywords:** passive acoustic monitoring, self-supervised learning, novelty detection,
disentangled representations, killer whales, DCLDE 2027

---

*Word count: ~400 words (target 250–500)*
