# Data Pipeline — Split Strategy Review (Dec 2026)

Analysis of `data/processed/windows.parquet` (87,291 windows) and
`src/dislib/data/splits.py`. Findings are grounded in the actual
parquet counts, not assumptions.

---

## The strategy itself is correct

Deployment-grouped splits are the **only defensible choice**. Consecutive
windows from the same deployment are near-duplicates — same recorder,
same location, overlapping time. Random-by-window splitting would leak
them across train/test, making every metric artificially optimistic.

The daily time-bucket refinement (`deployment_time_bucket: D` in
`configs/data.yaml`) was also correct. The original coarse grouping
produced an 11/2/87 split; daily buckets fixed it to ~46/10/44.

---

## Five problems with the execution

### 1. Train is starved — test is 44% of data

```
train  40,171 windows  390 deployments
test   38,443 windows  387 deployments
val     8,677 windows   84 deployments
```

Every deployment containing **any** hidden-class window is exiled to
test entirely (`splits.py:52–54`). KW_OKW and UndBio span many
deployments, so a large chunk of data leaves training. The result is
a near-50/50 train/test split instead of the normal 70/15/15.

This directly limits training data for the SSL model. Combined with
the dimensional collapse issue in the training code (see
`src/dislib/train/CLAUDE.md`), 40K windows is tight.

**Partial fix:** Consider a "proxy train" strategy — keep hidden-class
windows in training with their labels masked (treat as `unknown`),
rather than removing the entire deployment. This recovers the
recording-condition signal without leaking the hidden class identity.

---

### 2. Background is essentially absent from test

```
background — train: 1,536   val: 383   test: 81
```

Background comes only from SIMRES (the sole strong provider per
`configs/data.yaml`). The random deployment assignment gave almost all
SIMRES deployments to train/val. Test has 81 background windows out
of 38,443 total (0.2%).

Background is the "nothing here" anchor for novelty scoring. The kNN
novelty detector uses training-set embeddings as reference; a
poorly-represented background class weakens novelty calibration.

**Fix:** Stratify SIMRES deployment assignment to guarantee at least
30% of SIMRES deployments land in test. Add an assertion to
`schema.validate()` checking that background appears in all three splits.

---

### 3. Val has no hidden classes — checkpoint selection is misaligned

Val set: **0 KW_OKW, 0 UndBio** (all hidden windows go to test).

`best.pt` is selected by val_loss (NT-Xent on val). But val_loss
measures contrastive quality on seen classes, while the paper metric
is novelty AUROC on hidden classes. These are decoupled. The model
that minimises val_loss is not necessarily the model with the best
novelty detection — confirmed empirically: best.pt (epoch 25,
val_loss) has AUROC_far 0.534 while last.pt (epoch 150, kNN peak)
has AUROC_far 0.577.

**Fix:** Add a novelty-proxy checkpoint criterion. Hold out one small
seen class (e.g. KW_NRKW, 1,845 train windows) from the training
distribution and compute a "proxy novelty AUROC" on val at each
checkpoint epoch. Use that — not val_loss — to select best.pt.

---

### 4. Humpback dominates training at 36.6%; background is 3.8%

```
HW:         14,701  (36.6%)
KW_SRKW:     9,569  (23.8%)
AB:          4,848  (12.1%)
KW_TKW:      4,342  (10.8%)
KW:          3,330   (8.3%)
KW_NRKW:     1,845   (4.6%)
background:  1,536   (3.8%)
```

The `per_class_cap: HW: 25000` in `configs/data.yaml` was never
binding — HW count after all filtering was 14,701 < 25,000. The cap
is too high.

More critically, background is severely underrepresented at 3.8%.
The model sees a humpback call in 1 of every 3 training steps, but
"silence" only 1 in 26. This biases the embedding space toward the
HW/KW cluster and away from the background anchor.

**Fix:** Lower `per_class_cap: HW` to ~8,000–10,000 (roughly 2×
the next-largest class). Consider adding a `per_class_cap: background`
floor (minimum) rather than ceiling.

---

### 5. 123 tiny deployments weaken site positives

```
Deployments with ≤ 5 windows:  123 of 861
Deployments with = 1 window:    21
```

The site positive strategy (`s7_train_biosite.py:206–219`) searches
the batch for within-deployment partners. With batch_size=64 and
~390 training deployments, most batches have zero genuine partners
regardless. Singleton deployments always hit the `j = (i+1)%B`
fallback.

This isn't a code bug but a data property. The site signal comes
almost entirely from synthetic shared-channel augmentation (same
gain + EQ applied to two different windows), not from true recording
pairs. This is the CDPAM design, but it's weaker than intended.

**Mitigation:** Pre-group windows by deployment and ensure each
training batch is sampled to maximise within-deployment pairs (a
grouped sampler). The current `ShardSortedSampler` groups by shard,
not deployment, so deployment partners rarely co-occur in a batch.

---

## Actual split counts at a glance

| Provider | train | val | test | notes |
|---|---|---|---|---|
| DFO_CRP | 20,362 | 4,861 | 25,890 | 76% of raw annotations |
| DFO_WDLP | 4,483 | 1,295 | 603 | |
| JASCO_VFPA | 6,794 | 1,049 | 2,493 | |
| JASCO_VFPA_ONC | 1,005 | 148 | 306 | |
| ONC | 362 | 137 | 1,187 | |
| OrcaSound | 1,726 | 16 | 219 | only 16 val windows |
| SIMRES | 3,794 | 652 | 630 | sole background source |
| SIO | 1,645 | 519 | 520 | |
| SMRUConsulting | 0 | 0 | 1,196 | entirely in test |
| UAF_NGOS | 0 | 0 | 5,399 | held-out provider |

Hidden classes in test only: KW_OKW 1,931 + UndBio 8,300 = 10,231 windows.
