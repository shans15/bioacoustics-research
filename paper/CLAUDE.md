# paper/CLAUDE.md — Turning the DIS into a publishable paper

You are working inside `bioacoustics-research/paper/`. The research code lives in the
parent repo (read `../CLAUDE.md` first: it is the research spec). This folder holds
everything needed to turn that research into a peer-reviewed paper.

**Owner:** Sarthak (FAU M.S. AI). **Advisor / likely co-author:** Prof. Ali K. Ibrahim.
**Goal:** a peer-reviewed publication of the DIS, written so that it can be cited and reused.

Work through the phases below **in order, one at a time**. Each phase ends with a file in
this folder and a short summary to Sarthak. **Stop at every "⏸ CHECKPOINT" and wait for
approval** before continuing. Prompts for each phase are at the bottom, ready to paste.

---

## 0. Ground rules (apply to every phase)

1. **Never invent a number.** Every number in the manuscript must trace to a file under
   `../outputs/` or `../data/`. Numbers enter LaTeX only through the generated file
   `manuscript/numbers.tex` (macros like `\simclrNearAUROC`), produced by
   `scripts/make_numbers.py`. No hand-typed results.
2. **Never invent a citation.** Every reference needs a verified DOI, arXiv ID or official
   URL that you actually opened. Unverified → `\callout{cite needed}` instead.
3. **Call-outs, not silence.** Whenever something is weak, missing, inconsistent or
   unverifiable, write a call-out (format below) and keep going. Never paper over a gap.
4. **Read-only on research code.** Do not edit `../src`, `../scripts` or `../configs` except
   inside an experiment task Sarthak approved in Phase 4. Never delete result files;
   supersede them.
5. **Spending money needs approval.** No RunPod / GCP / Kaggle runs without an explicit
   yes, with an estimate of GPU-hours and cost.
6. **Out of scope:** the CAP 6415 CV project (`src/whaledet`, `configs/cv`, `outputs/cv`,
   `docs/cv_project_plan.md`). Ignore it unless asked.
7. **Voice.** Plain, precise academic English. Sarthak's own voice, no hype words
   ("novel", "groundbreaking", "leverage", "delve"). Short sentences. Claims sized to
   evidence.
8. **Work on a branch:** `git checkout -b paper` before Phase 1. Commit after each phase.
   Never commit `*.pt`, data, or anything over 5 MB.

### Call-out format

Inline in any markdown file:

```
> [!CALLOUT] <BLOCKER|MAJOR|MINOR> · <short title>
> Issue: <what is wrong or missing>
> Evidence: <file:line, command output, or number>
> Fix: <concrete action> · Owner: <Claude|Sarthak|Ibrahim> · Effort: <S|M|L>
```

In LaTeX: `\callout{...}` (defined in the template to render as a red box; disabled for
submission with `\renewcommand{\callout}[1]{}`). Every call-out is also appended to
`CALLOUTS.md` with an ID (C-001, C-002 …) and a status (open / fixed / won't fix).

- **BLOCKER** — the paper cannot be submitted with this (unsupported core claim, broken
  result, data leakage).
- **MAJOR** — a reviewer will likely reject or demand it (missing baseline, single seed,
  single held-out provider).
- **MINOR** — polish, wording, a figure that could be clearer.

---

## Folder layout (create in Phase 0)

```
paper/
├── CLAUDE.md               # this file
├── STATE.md                # Phase 0: what exists, what state it is in
├── SKILLS.md               # Phase 1: skills inventory + recommendations
├── RESULTS_AUDIT.md        # Phase 2: integrity audit of every result
├── CLAIMS.md               # Phase 3: claim → evidence map + framing decision
├── EXPERIMENTS_TODO.md     # Phase 4: prioritized experiments, costs, status
├── VENUE.md                # Phase 5: venue choice, format rules, deadlines
├── CALLOUTS.md             # running list of every call-out
├── ADVISOR_PACKAGE.md      # Phase 9: what to send Prof. Ibrahim
├── scripts/
│   ├── build_results_table.py   # Phase 2: canonical results from run dirs
│   ├── make_numbers.py          # Phase 6: results → manuscript/numbers.tex
│   └── figures/                 # Phase 7: one script per figure
├── results/
│   └── canonical.csv       # Phase 2: the ONLY results table the paper uses
├── manuscript/
│   ├── main.tex            # Phase 5 template (IEEE conference, 4+1 pages)
│   ├── numbers.tex         # generated, never hand-edited
│   ├── refs.bib            # verified references only
│   ├── sections/           # one .tex per section
│   └── figures/            # generated PDFs/PNGs
└── reviews/                # Phase 8: internal review reports
```

---

## Phase 0 — Orient (no writing yet)

Read: `../CLAUDE.md`, `../README.md`, everything in `../docs/` (especially
`paper-notes.md` and `architecture-overview.md`), `../outputs/results/summary.md` and
every CSV in `../outputs/results/`, the run folders under `../outputs/runs/`, the configs in
`../configs/train/`, `git log --oneline -50` and `git status`.

Write `STATE.md`: pipeline stages done / partial / not started; which trained checkpoints
exist (path, epoch, config, git commit); which result files exist and which run produced
each; known method deviations (from `paper-notes.md`); repo hygiene issues.

Known issues to verify and log as call-outs if confirmed (found in a quick look on
2026-12-12, not yet verified):
- `../outputs/results/summary.md` has **duplicated rows and misaligned columns** (rows have
  different numbers of cells than the header). It cannot be trusted as-is.
- One `perch` row is **0.5000 in every metric** — looks like a failed or degenerate run.
- Several versions of the same model (`_fixed`, `_v2`, `ep25`, `ep150`) with no recorded
  explanation of what changed.
- `biosite_v2_*` novelty AUROCs are **below 0.5** — possible score-sign inversion or a bug.
- In the current numbers, bio/site does **not** beat SimCLR or the supervised baseline on
  near/far novelty AUROC, and most AUROCs sit between 0.40 and 0.66.
- Uncommitted changes on the main branch; `rtdetr-l.pt` (66 MB) and `yolov8n.pt` in the
  repo root.
- Batch-size asymmetry (SimCLR 256 vs bio/site 64), foreign-noise augmentation disabled,
  checkpoint selection by validation NT-Xent loss (all from `paper-notes.md`).

⏸ CHECKPOINT — show the summary of STATE.md.

---

## Phase 1 — Skills: what we have, what to add

**Goal:** the smallest set of Claude Code skills that genuinely helps write, check and
review this paper. Fewer, better skills beat a large pile.

1. **Inventory what is installed:** `~/.claude/skills/`, `./.claude/skills/` and
   `../.claude/skills/`, plus installed plugins (`claude plugin list` or `/plugin`). For each,
   note name, purpose, and whether it helps this paper.
2. **Evaluate candidates.** Start with these (found 2026-12-12; re-check that each repo
   still exists and is maintained):
   - K-Dense-AI **scientific-agent-skills** (formerly claude-scientific-skills):
     `literature-review`, `scientific-writing`, `peer-review`,
     `scientific-critical-thinking`, `research-lookup`, citation management.
     https://github.com/K-Dense-AI/claude-scientific-skills
   - Orchestra-Research **AI-Research-SKILLs** → `20-ml-paper-writing` (ML paper writing
     with LaTeX templates + citation verification; academic plotting).
     https://github.com/Orchestra-Research/AI-Research-SKILLs
   - Alexyskoutnev **research-skills** (abstract / intro / method / results / caption /
     rebuttal writing, sentence audit). https://github.com/Alexyskoutnev/research-skills
   - bahayonghang **academic-writing-skills** (`paper-audit`, `latex-paper-en`,
     `bib-search-citation`). https://github.com/bahayonghang/academic-writing-skills
   - weinaike **overleaf-latex-skill** (IEEE scaffolding, compile-and-fix, pre-submission
     checks). https://github.com/weinaike/overleaf-latex-skill
   - Also search for anything specific to **bioacoustics / audio ML** papers or
     **reproducibility checklists**.
3. **Score each candidate:** relevance to *this* paper (ML + audio, IEEE 4-page
   conference, then journal), overlap with others, maintenance (last commit, stars,
   issues), and **safety**: read the full `SKILL.md` and every script it runs before
   recommending it. Flag any skill that runs network calls, shell scripts or installs
   packages.
4. **Recommend at most 6**, mapped to phases (e.g. literature review → Phase 6
   related work; peer-review → Phase 8; LaTeX → Phase 5). Install them **project-scoped**
   into `paper/.claude/skills/`, pinned to a commit hash.
5. If no skill fits a need, propose a small custom skill for it (e.g. `results-to-latex`
   that enforces Ground rule 1).

Write `SKILLS.md` (table: skill · source · commit · use in phase · risk · decision).
⏸ CHECKPOINT — Sarthak approves the list **before anything is installed**.

---

## Phase 2 — Results audit (the most important phase)

**Goal:** a single, trustworthy results table with provenance, before a word of the paper
is written.

1. For every model (Perch, supervised, SimCLR, bio/site `h_bio`, bio/site `h_site`), find
   the run directory, checkpoint, resolved config, git commit, and the embeddings file that
   produced each results CSV. Record gaps.
2. Write `scripts/build_results_table.py`: re-runs `../scripts/evaluate.py` (or reads the
   per-run CSVs) and produces `results/canonical.csv`, one row per (model, checkpoint,
   seed), with columns for provenance (run dir, config hash, commit, date).
3. Investigate each suspicious result from Phase 0 (all-0.5 Perch, AUROC < 0.5, the
   `_fixed` / `v2` variants). Find the cause in the code and runs; don't guess.
4. Sanity checks: alignment of embeddings with `windows.parquet`; hidden classes and
   held-out provider absent from training rows; score direction (higher = more novel);
   a random-embedding control (should give AUROC ≈ 0.5); a "perfect" control (oracle
   label embedding → AUROC ≈ 1.0).
5. Write `RESULTS_AUDIT.md`: what each number means, which runs are valid, which are
   superseded and why, and the call-outs.

⏸ CHECKPOINT — Sarthak reviews `canonical.csv` and the audit.

---

## Phase 3 — Claims and framing

Write `CLAIMS.md`:

1. List every claim the paper might make (e.g. "bio/site improves near-OOD novelty AUROC
   over SimCLR", "h_site captures provider identity", "Perch transfers poorly to unseen
   providers").
2. For each: the evidence in `canonical.csv`, effect size, whether it would survive seeds
   and confidence intervals, and a verdict: **supported / weak / unsupported / untested**.
3. Recommend one framing, honestly, from what the evidence supports:
   - **(a) Method paper:** bio/site works. Needs clear wins with CIs.
   - **(b) Analysis / negative-result paper:** "Does disentangling recording conditions
     help novelty detection under site shift? Not reliably — here's why." Valid and
     publishable if done rigorously.
   - **(c) Benchmark paper:** a leave-one-provider-out novelty-detection benchmark on
     DCLDE 2027, with Perch / supervised / SimCLR / bio/site as baselines. Most reusable
     and most citable.
   Often (c) + (a or b) combined is strongest.
4. One-sentence contribution statement for the chosen framing.

⏸ CHECKPOINT — Sarthak (and ideally Prof. Ibrahim) picks the framing.

---

## Phase 4 — Experiment gaps

Write `EXPERIMENTS_TODO.md`: what reviewers will demand for the chosen framing, ranked
by (impact on acceptance) ÷ (cost). Expect at least:

- **Multiple seeds** (≥3) for every trained model; bootstrap 95% CIs on AUROC.
- **Leave-one-provider-out** over 3–4 providers instead of one held-out provider
  (currently `UAF_NGOS` only).
- **Fair comparison:** bio/site at batch 256 (matching SimCLR), or SimCLR at 64.
- **Ablations:** no site head; no decorrelation penalty; augmentation variants
  (per-bin gain fix on/off, EQ only); 8 kHz vs 12 kHz bandwidth on the providers that
  allow it.
- **Checkpoint selection:** report `best.pt` vs `last.pt`, or select on a validation
  hidden-class proxy.
- **One more frozen bioacoustic baseline** besides Perch (check what is current and
  freely available).
- Re-run anything invalidated by the Phase 2 audit.

For each item: exact command(s), compute (GPU-hours, which provider), cost estimate,
and what result would change the paper. Do not run anything until approved.

⏸ CHECKPOINT — Sarthak approves which experiments to run and the budget.

---

## Phase 5 — Venue and template

Write `VENUE.md` after checking current calls for papers (do not trust these dates
without verifying):
- **DCLDE 2027**, Cornell, Ithaca, Aug 2–6, 2027 — the dataset's own workshop; abstract
  deadline not yet announced. Primary audience.
- **ICASSP 2028** (IEEE, 4 pages + 1 references; deadline ~Sept 2027).
- **DCASE 2027 Workshop** (deadline usually early summer).
- **Interspeech 2027** (deadline Feb 9, 2027 — only if results are already solid).
- Journal extension afterwards: **JASA / JASA Express Letters**, **Ecological
  Informatics**, or **TMLR**.

Set up `manuscript/` with the IEEE conference template (works for ICASSP, DCASE with
minor changes), the `\callout` macro, `numbers.tex` input, `refs.bib`, and a
`Makefile`/`latexmk` build. Confirm it compiles.

---

## Phase 6 — Write, one section at a time

Order: **Method → Experimental setup → Results → Related work → Introduction →
Abstract → Limitations & conclusion.** For each section:

1. Outline in bullet points in the section file as a comment; show Sarthak.
2. Draft prose. Every number comes from `numbers.tex`; every citation is verified.
3. Add call-outs wherever evidence is thin.
4. Self-check against the section checklist (from the chosen writing skill).
5. ⏸ Show the section; revise on feedback; commit.

Specific content to carry in:
- **Method:** the bio/site positive-pair rules (from `../CLAUDE.md` §1), encoder,
  projector, losses, augmentations as *actually implemented* (per `paper-notes.md`:
  per-bin gain, EQ tilt, SpecAugment; foreign noise disabled).
- **Experimental setup:** DCLDE 2027 dataset, providers, 8 kHz shared bandwidth and why
  (DFO_CRP is 76% of annotations), hidden classes (`KW_OKW` near, `UndBio` far),
  held-out provider(s), deployment-grouped splits, metrics.
- **Related work:** PAM-SimCLR (Acs, Ibrahim, Zhuang & Chérubin, PLOS Comp Bio 2026),
  CDPAM (Manocha et al., 2021), SimCLR, COLA, Perch 2.0, domain-invariant bioacoustic
  representations (Moummad et al.), OOD detection (kNN, Mahalanobis), the DCLDE 2027
  dataset paper (Scientific Data, 2025). Use the literature-review skill to check for
  anything newer; log what you searched.
- **Limitations:** take them from `paper-notes.md` and the Phase 2 audit, stated plainly.

---

## Phase 7 — Figures and tables

One script per figure in `scripts/figures/`, reading only `results/canonical.csv`,
embeddings files or `windows.parquet`. Expected set:
1. Architecture diagram (bio/site heads and positive-pair rules).
2. Main results table: models × metrics, mean ± CI.
3. Leakage table: provider-ID and species accuracy from `h_bio` and `h_site`.
4. UMAP of `h_bio` vs `h_site`, coloured by class and by provider.
5. Novelty score distributions (known vs hidden) or ROC curves.
6. Discovery curve, if the framing uses it.
IEEE column width, readable at print size, colour-blind safe, vector PDF.

---

## Phase 8 — Internal review

1. Run the peer-review skill on the full draft as a **strict reviewer for the target
   venue**. Save to `reviews/review_1.md`.
2. Launch a **separate subagent that has not seen the drafting** to review the paper
   cold against the code and `canonical.csv`: does every claim match the evidence?
   Save to `reviews/redteam_1.md`.
3. Reproducibility checklist: code release plan, splits release, seeds, compute used,
   data access instructions, licence.
4. Convert every finding into a call-out; fix or mark "won't fix" with a reason.

---

## Phase 9 — Advisor package and release

Write `ADVISOR_PACKAGE.md` for Prof. Ibrahim: one-paragraph summary, chosen framing,
the main table, open call-outs he needs to decide on, authorship question, proposed
venue and timeline. Plan the public release: GitHub (code + configs + splits as a
benchmark), Hugging Face (trained encoder), arXiv preprint before DCLDE 2027.

---

## Phase 10 — Literature review (standalone)

**Goal:** A self-contained 8–12 page literature review Prof. Ibrahim can read independently
of the paper. This is the intellectual foundation: where the DIS sits, what it builds on,
and what gap it fills. **Fully independent of experiment results — start any time.**

Write `lit-review/lit_review.md` and populate `manuscript/refs.bib` with verified entries.

Sections (write in this order):
1. **Passive acoustic monitoring and the annotation bottleneck** — scale of PAM data,
   the gap between collection and expert review, why novelty detection matters.
2. **Self-supervised learning for audio** — SimCLR (Chen et al., 2020), COLA (Saeed et al.,
   2021), contrastive audio pre-training broadly; what transfers and what doesn't.
3. **SSL for bioacoustics / PAM** — PAM-SimCLR (Acs, Ibrahim, Zhuang & Chérubin,
   PLOS Comp Bio 2026), any follow-on work; what it showed and what it left open.
4. **Bioacoustic foundation models** — Perch 2.0 / BirdNET and their transfer to marine
   audio; Moummad et al. domain-invariant representations; limits of general-purpose models.
5. **Disentangled representation learning** — CDPAM (Manocha et al., 2021) as the direct
   methodological ancestor; other audio disentanglement work; what disentanglement buys.
6. **Out-of-distribution and novelty detection** — kNN-distance (Sun et al., 2022 KNN OOD),
   Mahalanobis (Lee et al., 2018), max-softmax (Hendrycks & Gimpel, 2017); AUROC as the
   standard metric; why novelty detection differs from classification.
7. **Domain / recorder shift in PAM** — how hydrophone sensitivity, site noise, and gain
   variation affect learned representations; why site shift is an under-studied axis.
8. **Gap and contribution** — one paragraph: what none of the above does that this paper
   does. No hype. Sized exactly to what the evidence supports.

Rules:
- Every citation needs a verified DOI or arXiv ID you actually opened.
- Unverified → `[CITE NEEDED: description]` placeholder, logged in CALLOUTS.md.
- No invented numbers. If a paper reports a number you want to quote, link to the source.
- Use WebSearch / WebFetch to verify every paper exists before citing it.

⏸ CHECKPOINT — show the finished `lit_review.md` before moving on.

---

## Phase 11 — Research proposal / problem statement (standalone)

**Goal:** A 3–5 page document Prof. Ibrahim can read to understand the motivation,
research question, hypotheses, and contribution before seeing any results.
**Non-results-dependent — start once Phase 3 framing is complete (or use the Phase 0
STATE.md framing as a placeholder).**

Write `proposal/proposal.md`. Sections:

1. **Motivation** — why PAM novelty detection is unsolved; why site/recorder shift
   is the specific bottleneck this work attacks (1–2 paragraphs, no results needed).
2. **Background** — 3–4 sentences on CDPAM, PAM-SimCLR, Perch; what each contributes
   and what each leaves open. This is the condensed version of Phase 10.
3. **Research question** — one sentence, exactly as it appears in CLAUDE.md §1.
4. **Hypotheses** — three falsifiable statements:
   H1: h_bio will show lower provider-ID leakage than a standard SimCLR embedding.
   H2: h_bio will achieve higher novelty AUROC on hidden classes at an unseen site.
   H3: h_site will encode provider identity better than h_bio (measurable via linear probe).
5. **Methodology overview** — 1 page: dataset (DCLDE 2027, stats from STATE.md), model
   (ResNet18 + two-head split), positive-pair rules, evaluation protocol.
6. **Expected contributions** — honest list; use the framing from CLAIMS.md Phase 3
   (or the Phase 0 STATE.md framing if Phase 3 is not done).
7. **Timeline** — brief Gantt covering remaining phases.

⏸ CHECKPOINT — show the finished `proposal.md`.

---

## Phase 12 — Methods document (standalone)

**Goal:** A 5–8 page technical document describing exactly what was built and run —
the authoritative record for reproducibility and for the DIS final report.
**Non-results-dependent — describes the implementation, not the numbers.**

Write `methods/methods.md`. Use the architecture overview (`docs/architecture-overview.md`),
configs (`configs/`), paper-notes (`docs/paper-notes.md`), and actual source files as
primary sources. Describe what was *actually implemented*, not the spec.

Sections:
1. **Dataset** — DCLDE 2027; provider table (name, n_annotations, sample_rate, strength);
   hidden classes and held-out provider; shared 8 kHz bandwidth and justification.
2. **Window construction** — 5 s windows; event-centred for labelled, background from SIMRES
   only; deployment-grouped splits; schema invariants.
3. **Feature extraction** — 32 kHz resample; log-mel 128 × ~500; pre-cached spectrograms.
4. **Model architecture** — ResNet18 (timm, 1-channel, emb_dim=512); split into h_bio (256)
   / h_site (256); two independent ProjectionHeads (512→128); decorrelation loss (disabled).
5. **Augmentations** — what was actually applied (per-bin gain ±12 dB, EQ tilt ±12 dB,
   SpecAugment 2 time + 1 freq mask); what was NOT applied (foreign-noise mix, global gain);
   how bio/site views differ.
6. **Training** — SimCLR: batch=256, temp=0.5, 150 epochs, seed=0; BioSite: batch=64,
   temp=0.5, 150 epochs, seed=0; AdamW, cosine LR, checkpoint selection by val NT-Xent.
7. **Evaluation protocol** — kNN (k=20) novelty score; AUROC near/far; FPR@95TPR;
   provider-leakage probe; species-from-site probe; cluster purity (HDBSCAN); discovery
   curve; deployment-mean site correction for baselines.
8. **Known deviations from the design spec** — gain augmentation (BN cancellation, fix),
   foreign-noise mix (disabled), batch asymmetry, single seed; lifted verbatim from
   `docs/paper-notes.md`.

Every number must come from a config or source file, not from memory.

⏸ CHECKPOINT — show the finished `methods.md`.

---

## Phase 13 — Results report (standalone)   ⛔ BLOCKED

**Requires:** `results/canonical.csv` from Phase 2 (needs eval bug fixes first — C-002,
C-003, C-004, C-012).

**Goal:** All tables and figures with analysis, including what didn't work. This is the
extended version of the paper's results section — no page limit, full honesty.

Write `results/results_report.md`. Content mirrors Phase 6 results section but with:
- Full metric table (all models × all metrics, mean ± CI across seeds)
- Per-provider breakdown of heldout_provider_f1
- Ablation table (batch size, temperature, decorrelation on/off)
- "What didn't work" section: h_bio collapse, v2 training failure, epoch-seed bug
- Leakage analysis with the adjusted-leakage correction from C-012 notes

⏸ CHECKPOINT — show the finished `results_report.md`.

---

## Phase 14 — Supplementary material   ⚠ PARTLY BLOCKED

**Non-blocked parts (start any time):** dataset statistics, provider table, hyperparameter
tables, window/split counts. **Blocked parts:** ablation result tables (need clean runs).

Write `manuscript/supplementary.tex` (IEEE supplementary format) and
`supplementary/supplementary.md` (markdown version for the professor package). Sections:

A. Full dataset statistics — provider × class × split counts; sample-rate table; GCS key
   structure; annotation strength breakdown.
B. Hyperparameter tables — all configs verbatim; number of parameters per model.
C. Full metric tables — every result file in `outputs/results/`, clearly labelled with
   checkpoint, commit, eval code version, and what was fixed vs not.
D. Per-provider F1 breakdown — heldout_provider_f1 broken out by species.
E. Ablation results — batch size, temperature, decorrelation weight. *(blocked)*
F. Compute log — GPU-hours per training run, hardware, wall-clock time.

⏸ CHECKPOINT — show the finished non-blocked sections; mark blocked sections as stubs.

---

## Phase 15 — DIS final report (assembly)   ⛔ BLOCKED

**Requires:** Phases 10–14 complete (and clean experiment results from Phase 13).

**Goal:** The formal FAU M.S. DIS course deliverable. Longer and less compressed than
the paper; covers everything the professor needs to grade the research. Typically 20–40
pages including bibliography.

Write `dis-report/dis_report.md` by assembling:
- Cover page (title, author, advisor, date, course)
- Executive summary (1 page)
- Literature review (Phase 10, full text)
- Research proposal (Phase 11, condensed to 2 pages)
- Methods (Phase 12, full text)
- Results and analysis (Phase 13, full text)
- Discussion and limitations (from manuscript Phase 6)
- Conclusion and future work (from manuscript Phase 6)
- Bibliography (from `manuscript/refs.bib`)
- Appendix A: Supplementary tables (Phase 14)
- Appendix B: Reproducibility instructions (Phase 18)

⏸ CHECKPOINT — show the assembled outline with section lengths before writing.

---

## Phase 16 — Slides (advisor meeting + DCLDE 2027 talk)

**Goal:** Two decks from the same source material:
- **Advisor deck** (20–25 slides): for the Prof. Ibrahim meeting; honest current state,
  open questions, what approval is needed. Can be built NOW from STATE.md + methods.
- **Conference deck** (25–30 slides): for DCLDE 2027; assumes results are complete.

Write `slides/advisor_deck.md` and `slides/conference_deck.md` as Marp-compatible
Markdown (fenced code blocks with `marp: true` front matter), so they compile to PDF
with `marp --pdf`. Do not use PowerPoint or Google Slides.

**Advisor deck — build now. Structure:**
1. Title + one-sentence RQ
2. Why this matters (PAM scale + annotation gap, 1 slide)
3. The gap (what prior work leaves open, 2 slides)
4. Method overview (architecture diagram as ASCII/text, positive-pair rules, 3 slides)
5. Dataset (DCLDE 2027, provider table, 2 slides)
6. Current results (best honest numbers, caveats, 3 slides)
7. Known issues (key BLOCKERS from CALLOUTS.md, 2 slides)
8. What's next (experiment plan, timeline, 2 slides)
9. Questions for Prof. Ibrahim (1 slide)

**Conference deck** — scaffold structure now; fill result slides after Phase 13.

⏸ CHECKPOINT — show the advisor deck first; get approval; then scaffold the conference deck.

---

## Phase 17 — DCLDE 2027 abstract

**Goal:** A 250–500 word abstract for the DCLDE 2027 workshop submission. The call for
papers is not yet open (deadline TBD); draft now so it is ready when the call opens.

Write `abstract/dclde_abstract.md`. Structure (each point ≈ 1–2 sentences):
1. Context — PAM scale, annotation bottleneck, why novelty matters for killer whale monitoring.
2. Problem — existing SSL methods do not model recorder/site variation; Perch and SimCLR
   baselines exist but disentanglement has not been tried for PAM novelty detection.
3. Method — DCLDE 2027 dataset; bio/site two-head encoder; positive-pair rules; 8 kHz
   shared bandwidth; evaluation on hidden classes KW_OKW and UndBio, held-out UAF_NGOS.
4. Results — report best honest numbers from STATE.md; mark as preliminary if experiments
   are not yet clean.
5. Conclusion / contribution — one sentence on what this adds.

If results are not clean when the call opens, submit with "preliminary results show X;
full results to be presented at the workshop" — this is acceptable for workshop abstracts.

⏸ CHECKPOINT — show the finished abstract.

---

## Phase 18 — Reproducibility package

**Goal:** Everything someone needs to rerun the experiments from scratch.
**Non-results-dependent — start any time.** Publish alongside the paper.

Deliverables:
1. **Updated `README.md`** — replace "Scaffold only" with the real status; add a
   "Quickstart" section (clone, install, set DIS_DATA_ROOT, run stage 1–7); note data
   access (GCS anonymous, DOI 10.25921/15ey-mh50).
2. **`paper/repro/REPRODUCE.md`** — step-by-step instructions: environment setup,
   GCS download (with the 84-file DFO_WDLP caveat from the GCS-key bug), feature
   caching, each training run with the exact command and expected runtime, evaluation.
3. **`paper/repro/SEEDS.md`** — record every seed used; note the epoch-seed bug (C-003)
   and when it was fixed.
4. **`paper/repro/COMPUTE.md`** — hardware used (MPS M5 Pro, RunPod A100/V100, Colab),
   wall-clock times, GPU-hours, cost per run.
5. **Splits release** — confirm `data/processed/windows.parquet` can be released (no
   raw audio, only window metadata); note the GCS bucket for audio reconstruction.
6. **Configs snapshot** — verify all `configs/*.yaml` files are committed and match the
   canonical runs; note any resolved config that overrides the YAML.

⏸ CHECKPOINT — show REPRODUCE.md and the updated README.md introduction.

---

## Ready-to-paste prompts

Paste these into Claude Code, one per session, from inside `paper/`.

**P0 — Orient**
> Read paper/CLAUDE.md fully, then do Phase 0. Create the folder layout, create the
> `paper` git branch, write STATE.md and start CALLOUTS.md. Verify each "known issue"
> listed in Phase 0 against the actual files before logging it. Stop at the checkpoint.

**P1 — Skills**
> Do Phase 1. Inventory every skill and plugin I already have, then evaluate the
> candidate skill repos listed (and search for better ones). Read each SKILL.md and its
> scripts before recommending. Write SKILLS.md with at most 6 recommendations mapped to
> phases, with install commands pinned to a commit. Don't install anything yet.

**P1b — Install (after I approve)**
> Install the skills I approved in SKILLS.md into paper/.claude/skills/, pinned to the
> listed commits. Confirm Claude Code sees them, and note in SKILLS.md how each was
> installed.

**P2 — Results audit**
> Do Phase 2. Trace every result to its run, checkpoint, config and commit. Write
> scripts/build_results_table.py and produce results/canonical.csv. Investigate the
> all-0.5 Perch row, the AUROCs below 0.5 and the _fixed/_v2 variants by reading the code
> and run folders. Add the random and oracle controls. Write RESULTS_AUDIT.md with
> call-outs. Do not run any paid compute.

**P3 — Claims**
> Do Phase 3 using only results/canonical.csv. Be blunt about which claims the evidence
> supports. Recommend a framing (method, negative-result, benchmark, or a combination)
> and write the one-sentence contribution.

**P4 — Experiments**
> Do Phase 4 for the framing I chose: <framing>. List the experiments reviewers will
> require, ranked by impact over cost, with exact commands, GPU-hours and cost. Don't run
> anything.

**P4b — Run (after approval)**
> Run experiments <IDs> from EXPERIMENTS_TODO.md as approved. Use the existing training
> and evaluate scripts. Log each run's directory, then rebuild results/canonical.csv and
> update RESULTS_AUDIT.md and CLAIMS.md.

**P5 — Venue + template**
> Do Phase 5. Verify current deadlines and page limits for the venues listed, write
> VENUE.md with a recommendation, and set up manuscript/ with the IEEE template, the
> \callout macro, numbers.tex and refs.bib. Make sure it compiles.

**P6 — One section** (repeat per section)
> Do Phase 6 for the <Method | Experimental setup | Results | Related work |
> Introduction | Abstract | Limitations & conclusion> section. Outline first and show me;
> then draft. Numbers only from numbers.tex, citations only verified ones, call-outs
> wherever evidence is thin.

**P7 — Figures**
> Do Phase 7. Write one script per figure under scripts/figures/, generate them into
> manuscript/figures/, and insert them into the draft. Check each at print size.

**P8 — Review**
> Do Phase 8. Run the peer-review skill as a strict <venue> reviewer, then launch a
> separate subagent that hasn't seen the drafting to check every claim against the code
> and canonical.csv. Turn findings into call-outs and fix what you can.

**P9 — Advisor package**
> Do Phase 9. Write ADVISOR_PACKAGE.md for Prof. Ibrahim and the release plan.

**P10 — Literature review**
> Do Phase 10. Write paper/lit-review/lit_review.md: a standalone 8–12 page literature
> review covering PAM and the annotation bottleneck, SSL for audio, SSL for bioacoustics /
> PAM-SimCLR, bioacoustic foundation models (Perch, Moummad et al.), disentangled
> representation learning (CDPAM), OOD/novelty detection, domain shift in PAM, and a
> gap-and-contribution paragraph. Use WebSearch/WebFetch to verify every citation before
> including it. Any paper you cannot verify gets a [CITE NEEDED] placeholder logged in
> CALLOUTS.md. Populate manuscript/refs.bib with the verified entries in BibTeX.

**P11 — Research proposal**
> Do Phase 11. Write paper/proposal/proposal.md: a standalone 3–5 page research proposal
> covering motivation, background, research question, three falsifiable hypotheses,
> methodology overview, expected contributions, and a brief timeline. Use the framing from
> CLAIMS.md if Phase 3 is done; otherwise use STATE.md. No invented results.

**P12 — Methods document**
> Do Phase 12. Write paper/methods/methods.md: a standalone 5–8 page technical methods
> document describing exactly what was built and run. Primary sources are
> docs/architecture-overview.md, docs/paper-notes.md, configs/, and src/. Describe the
> actual implementation, not the spec. Every number must trace to a config or source file.

**P14-partial — Supplementary (non-blocked sections)**
> Do the non-blocked parts of Phase 14: dataset statistics, provider table, hyperparameter
> tables, window/split counts, compute log. Write paper/supplementary/supplementary.md.
> Leave result ablation tables as clearly-labelled stubs.

**P16a — Advisor slides**
> Do Phase 16, advisor deck only. Write paper/slides/advisor_deck.md as Marp-compatible
> Markdown. 20–25 slides: RQ, motivation, gap, method, dataset, current results (honest,
> with caveats), known issues, what's next, questions for Prof. Ibrahim.
> Confirm it compiles: marp --pdf paper/slides/advisor_deck.md

**P16b — Conference slides (scaffold)**
> Scaffold the conference deck (paper/slides/conference_deck.md) with slide titles and
> one-line content notes. Mark result slides as [TBD — after Phase 13].

**P17 — DCLDE abstract**
> Do Phase 17. Write paper/abstract/dclde_abstract.md: a 250–500 word DCLDE 2027 workshop
> abstract. Use best current numbers from STATE.md, mark as preliminary if experiments are
> not yet clean. No invented numbers.

**P18 — Reproducibility package**
> Do Phase 18. Update README.md to remove the "Scaffold only" text and add a real Quickstart
> section. Write paper/repro/REPRODUCE.md, SEEDS.md, and COMPUTE.md. Verify all configs
> are committed. Note the GCS-key DFO_WDLP caveat from CALLOUTS.md.

**P15 — DIS final report (assembly)   [run last]**
> Do Phase 15. Assemble paper/dis-report/dis_report.md from Phases 10–14 and the
> manuscript sections. Show the outline with section lengths before writing the full text.

**Status check (any time)**
> Summarize where we are: phase, open BLOCKER and MAJOR call-outs, and the next step.
