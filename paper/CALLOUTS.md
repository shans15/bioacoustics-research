# CALLOUTS.md — running list of every call-out

Format: ID · severity · short title · status (open / fixed / won't fix)

Each entry records what is wrong, the evidence pointing to it, and the concrete
fix needed. All entries in this file were verified against actual files before
being logged — no unverified issues appear here.

**Severity levels:**
- BLOCKER — paper cannot be submitted with this (unsupported core claim, broken result, data leakage)
- MAJOR — a reviewer will likely reject or demand it
- MINOR — polish, wording, a figure that could be clearer

---

## BLOCKERs

---

> [!CALLOUT] BLOCKER · C-001 · summary.md cannot be trusted
> Issue: `outputs/results/summary.md` has misaligned columns (rows have different numbers
> of pipe-delimited cells than the 21-column header) and 28 data rows for ~8 models,
> including duplicates. It was built by appending rows from successive eval runs at
> different times when the eval schema changed, so columns do not align.
> Evidence: `outputs/results/summary.md` lines 1–28; direct inspection shows rows with
> 15, 16, 19, and 21 cells against a 21-col header.
> Fix: Replace summary.md entirely with `results/canonical.csv` produced by
> `scripts/build_results_table.py` (Phase 2). Never read numbers from summary.md again.
> Owner: Claude · Effort: M · Status: open

---

> [!CALLOUT] BLOCKER · C-002 · AUROC inflated — OOD contamination in negative set
> Issue: `src/dislib/eval/run_eval.py` constructs the known-class negative set with
> `neg_mask = ~is_hidden`. This includes ~4,940 held-out provider rows (KW_SAR + KW_TKW
> from UAF_NGOS), which are legitimate species but from an unseen deployment. Using them
> as "known" negatives makes the OOD task easier than it would be on a truly
> deployment-fresh set, inflating novelty AUROC.
> Evidence: `memory/stage7-review-findings.md`; measured impact on biosite_ep150_bio:
> far-AUROC 0.5760 → 0.5113 after applying the fix.
> Fix: Change neg_mask to `~is_hidden & ~is_heldout_provider` (one line).
> Then re-run evaluate.py on every embedding. All current AUROCs are inflated.
> Owner: Sarthak (research code) · Effort: S · Status: open

---

> [!CALLOUT] BLOCKER · C-003 · SimCLR trained on identical augmented pairs every epoch
> Issue: `scripts/s5_train_simclr.py` calls `train_sampler.set_epoch(epoch)` to shuffle
> the data order, but never calls `train_ds.set_epoch(epoch)`. `SimCLRDataset._epoch`
> stays 0 throughout all 150 epochs. The augmentation RNG is seeded per epoch using
> `_epoch`, so every epoch generates the exact same set of augmented pairs. The model
> trains on 150 × epoch-0 augmentations.
> Evidence: `memory/stage7-review-findings.md`; `scripts/s5_train_simclr.py` line ~416.
> Fix: Add `train_ds.set_epoch(epoch)` immediately after `train_sampler.set_epoch(epoch)`.
> Then retrain SimCLR from scratch. Current `simclr_ep150.csv` results are invalid.
> Owner: Sarthak · Effort: S + retrain (3 GPU-hours) · Status: open

---

> [!CALLOUT] BLOCKER · C-004 · species_from_site never computed
> Issue: `src/dislib/eval/run_eval.py` lines 213–217 return NaN for `species_from_site`
> unconditionally. The function `species_from_site_accuracy` exists in `probes.py` but
> is never called from `run_eval.evaluate()`. This metric ("species probe accuracy from
> h_site — lower = better") is central to the disentanglement claim. Without it the
> paper cannot demonstrate that h_site is biology-free.
> Evidence: blank `species_from_site` column in `biosite_ep150_bio.csv`,
> `biosite_ep150_site.csv`; `memory/stage7-review-findings.md`.
> Fix: Call `species_from_site_accuracy` from `run_eval.evaluate()` for all embeddings
> (not only site ones — reporting it for bio embeddings is informative too).
> Owner: Sarthak · Effort: S · Status: open

---

## MAJORs

---

> [!CALLOUT] MAJOR · C-005 · h_bio near-collapse (255/256 dead dimensions)
> Issue: `embedding_std_mean` for `biosite_bio_ep150` = 0.0086, vs 0.213 for supervised
> and 89.68 for simclr. Per the 10-agent review, 255/256 dims of h_bio have std < 0.01
> (1% utilization). The bio head learned only ~3 live dimensions; kNN distances are
> essentially random. This explains why h_bio novelty AUROC ≈ 0.51–0.56 (barely above chance).
> Evidence: `outputs/results/biosite_bio_ep150.csv` column `embedding_std_mean`;
> `memory/stage7-review-findings.md`.
> Fix: Add a VICReg variance term on h_bio (and h_site). Also try BN on the encoder
> output before the split, and lower temperature if collapse persists after VICReg.
> Owner: Sarthak · Effort: M + retrain · Status: open

---

> [!CALLOUT] MAJOR · C-006 · biosite_v2 AUROCs below 0.5 — unexplained
> Issue: `biosite_v2_bio.csv` near-AUROC = 0.4328; `biosite_v2_site.csv` near-AUROC =
> 0.4056. AUROCs below 0.5 on a kNN-distance novelty score indicate either (a) a score
> sign inversion in the eval code for this run, (b) a training failure where hidden-class
> embeddings cluster closer to known-class centroids than any known-class example, or
> (c) a data-loading difference on the remote machine (run 20261211_233016_biosite ran
> at commit aad979c on RunPod).
> Evidence: `outputs/results/biosite_v2_bio.csv`, `biosite_v2_site.csv`.
> Fix: Investigate source of score inversion before including v2 results anywhere.
> Run `1 - AUROC` check; compare neg_mask between runs; check DataLoader on RunPod.
> Owner: Claude (Phase 2 audit) · Effort: S · Status: open

---

> [!CALLOUT] MAJOR · C-007 · Bio/site does not currently beat SimCLR on novelty AUROC
> Issue: Best h_bio near-AUROC = 0.564 (biosite_ep150_bio, last.pt); SimCLR = 0.637;
> supervised = 0.663. Bio/site is the weakest model on the primary metric. The core
> claim of the paper ("does disentanglement improve novelty detection?") is currently
> unsupported.
> Evidence: direct comparison of `simclr_ep150.csv` (near=0.637),
> `supervised_stage4.csv` (near=0.663), `biosite_ep150_bio.csv` (near=0.564).
> Fix: Fix C-002 (inflated AUROC), C-003 (SimCLR epoch seed), C-005 (h_bio collapse),
> C-008 (batch fairness), then retrain and re-evaluate. The result may still not beat
> SimCLR — if so, the paper framing must shift to analysis/benchmark (see Phase 3).
> Owner: Sarthak · Effort: L (full retrain pipeline) · Status: open

---

> [!CALLOUT] MAJOR · C-008 · Batch-size asymmetry: SimCLR 256 vs BioSite 64
> Issue: NT-Xent quality scales with the number of in-batch negatives. SimCLR uses
> batch=256 (510 negatives per anchor); BioSite uses batch=64 (126 negatives per anchor).
> This gives SimCLR a structural 4× advantage in contrastive signal density.
> Evidence: `configs/train/simclr.yaml:batch_size: 256`;
> `configs/train/biosite.yaml:batch_size: 64`; `docs/paper-notes.md`.
> Fix: Run BioSite at batch=256 on a GPU with ≥16 GB VRAM (the local MPS machine is
> the constraint). Report both B=64 and B=256 results; note if B=256 narrows the gap.
> Owner: Sarthak · Effort: S + retrain · Status: open

---

> [!CALLOUT] MAJOR · C-009 · Single seed — no cross-seed confidence intervals
> Issue: Every trained model uses seed=0. No multi-seed runs exist. The bootstrap CIs
> in some CSVs are within-run (over the test set), not across training seeds. A
> reviewer will require ≥3 seeds with bootstrap 95% CIs on AUROC.
> Evidence: `config.resolved.yaml` for all run dirs shows `seed: 0`.
> Fix: After fixing C-002/C-003/C-005, retrain every model 3× (seeds 0, 1, 2) and
> report mean ± CI. This is the largest compute ask; plan the budget in Phase 4.
> Owner: Sarthak · Effort: L · Status: open

---

> [!CALLOUT] MAJOR · C-010 · Single held-out provider — not leave-one-provider-out
> Issue: Only UAF_NGOS is withheld. Leave-one-provider-out over ≥3 providers is the
> minimum reviewers will accept for a site-generalisation claim. With one provider, the
> result could be specific to UAF_NGOS's characteristics.
> Evidence: `configs/data.yaml`; `docs/paper-notes.md` does not address this.
> Fix: Run leave-one-provider-out for 3–4 providers with sufficient test-set coverage.
> Phase 4 will scope this.
> Owner: Sarthak · Effort: L · Status: open

---

> [!CALLOUT] MAJOR · C-011 · Degenerate perch row (all 0.5000) in summary.md
> Issue: `outputs/results/summary.md` line 25 contains a row with
> `novelty_auroc_near = 0.5000` and every metric = 0.5000 (or close to it) for `perch`.
> This row does not appear in `outputs/results/perch.csv`, which has only one valid
> data row (near=0.5556, far=0.6270). The degenerate row was appended to summary.md
> from a failed or pre-fix eval run (likely before the site_correction bug was fixed
> at commit e46e7da), where kNN returned uniform distances.
> Evidence: `outputs/results/summary.md:25`; `outputs/results/perch.csv` (1 data row).
> Fix: Discard summary.md entirely (C-001). The valid perch result is in `perch.csv`.
> Owner: Claude (Phase 2) · Effort: S · Status: open

---

> [!CALLOUT] MAJOR · C-012 · cluster_purity includes heldout-provider rows
> Issue: HDBSCAN clustering in `run_eval.py` clusters all test-set rows, including
> heldout-provider rows (`is_heldout_provider=True, is_hidden=False`). KW_SAR is a
> heldout-provider class and appears in purity tables as `cluster_purity_KW_SAR = 0.985`
> across many result files. This is not a novelty metric — KW_SAR is a known class at
> an unknown site. Including it inflates purity for a class that should not be in the
> novelty analysis at all.
> Evidence: `memory/stage7-review-findings.md`; `cluster_purity_KW_SAR = 0.985` in
> `biosite_ep150_bio.csv`, `supervised_v2.csv`, etc.
> Fix: Filter to `is_hidden=True` rows only before computing cluster purity.
> Owner: Sarthak · Effort: S · Status: open

---

> [!CALLOUT] MAJOR · C-013 · simclr_ep150 embedding_std_mean = 89.677 — anomalous
> Issue: `outputs/results/simclr_ep150.csv` has `embedding_std_mean = 89.677`. Every
> other model is in the range 0.009–1.097. A value of 89 implies the backbone produces
> very large-magnitude activations, or the metric is computed on the un-normalised
> projector output rather than the backbone embedding. The novelty AUROC (0.637) is
> plausible, but the magnitude suggests possible numerical issues that could affect kNN
> distances.
> Evidence: `outputs/results/simclr_ep150.csv`; compare with `supervised_v2.csv` (0.213).
> Fix: Inspect how `embedding_std_mean` is computed in `run_eval.py`; verify which tensor
> (backbone vs projector) is being measured. Check whether the simclr_ep150 embeddings
> are L2-normalised before kNN.
> Owner: Claude (Phase 2) · Effort: S · Status: open

---

## MINORs

---

> [!CALLOUT] MINOR · C-014 · Uncommitted changes + large untracked binaries in repo root
> Issue: 11 files are modified but not staged on the paper branch. `rtdetr-l.pt` (66 MB)
> and `yolov8n.pt` are untracked in the repo root and absent from `.gitignore`. Risk of
> accidental commit of large binaries.
> Evidence: `git status`; paper/CLAUDE.md §0 rule 8 says never commit files > 5 MB.
> Fix: Add `*.pt` to `.gitignore` (or the specific filenames); commit or stash the 11
> staged modifications on main before resuming paper work.
> Owner: Sarthak · Effort: S · Status: open

---

> [!CALLOUT] MINOR · C-015 · README.md stale — still says "Scaffold only"
> Issue: `README.md` lines 46–48 say "Scaffold only. Plumbing … is implemented; research
> logic … is left as typed stubs." The full pipeline has been implemented and results exist.
> Evidence: `README.md:46–48`.
> Fix: Update README Status section before submission or any public release.
> Owner: Sarthak · Effort: S · Status: open

---

> [!CALLOUT] MINOR · C-016 · Foreign-noise mix disabled — paper description must be accurate
> Issue: Both SimCLR and BioSite have `foreign_noise_mix: false`. The CLAUDE.md spec lists
> additive foreign noise as a core channel augmentation. The implemented channel model is
> EQ + SpecAugment only (after the per-bin gain fix). The comparison is internally
> consistent, but the paper must describe what was actually implemented, not the spec.
> Evidence: `configs/train/biosite.yaml:foreign_noise_mix: false`;
> `configs/train/simclr.yaml` (flag absent); `docs/paper-notes.md`.
> Fix: State in the Method section that noise mixing was not implemented; note it as a
> limitation and future direction.
> Owner: Claude (Phase 6 writing) · Effort: S · Status: open

---

> [!CALLOUT] MINOR · C-017 · Checkpoint selection by val NT-Xent — best.pt ≠ best AUROC
> Issue: `best.pt` is selected by lowest validation NT-Xent loss on augmented pairs, not
> by downstream novelty AUROC. For biosite v1, best.pt (ep ~25) gives lower AUROC
> (0.509) than last.pt (ep 150, 0.564). The selection criterion is a training proxy, not
> the paper's primary metric.
> Evidence: `docs/paper-notes.md`; comparison of `biosite_ep150_bio.csv` (last.pt,
> AUROC 0.564) vs `biosite_bio_ep150.csv` (best.pt, AUROC 0.509).
> Fix: Report results for both best.pt and last.pt. For the canonical result, use
> whichever gives higher val-set novelty AUROC on a held-out proxy. Document the
> selection rule in the paper.
> Owner: Claude (Phase 2 / Phase 6) · Effort: S · Status: open
