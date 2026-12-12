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

**Status check (any time)**
> Summarize where we are: phase, open BLOCKER and MAJOR call-outs, and the next step.
