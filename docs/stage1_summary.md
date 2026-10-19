# Stage 1 — EDA summary (`Annotations.csv`)

Recomputed from `data/meta/Annotations.csv` on 2026-10-18. Numbers here supersede
the earlier draft table (two corrections applied: dataset tail, HW 8 kHz share).

## Load / integrity
| Check | Finding |
|---|---|
| Shape | **207,574 rows × 16 columns** |
| Missing freq bounds | **2,398** rows missing both `LowFreqHz` & `HighFreqHz` (OrcaSound) |
| Mostly-blank columns | `Ecotype` blank in 154,917; `KW_certain` blank in 149,415 |
| `FileOk` | **All True** (column carries no signal) |
| Cleanup done in notebook | dropped `Unnamed: 0`, added `Duration`, parsed `UTC` |

## ClassSpecies
| Class | Count | Share |
|---|---|---|
| HW | 124,977 | 60.2% |
| KW | 59,107 | 28.5% |
| UndBio | 11,821 | 5.7% |
| AB | 11,669 | 5.6% |

## Ecotype (KW only)
SRKW 20,908 · TKW 12,707 · NRKW 8,266 · SAR 8,078 · OKW 2,698
(bare KW with no ecotype = 59,107 − 52,657 = **6,450** → `KW_unknown`)

## Combined label — 9 classes
HW 124,977 · KW_SRKW 20,908 · KW_TKW 12,707 · UndBio 11,821 · AB 11,669 ·
KW_NRKW 8,266 · KW_SAR 8,078 · KW_unknown 6,450 · KW_OKW 2,698

## Dataset (sites) — 32 total
Top: WVanIsl 114,056 · NorthBc 44,818 · Field_HTI 6,360 · HaroStraitNorth 5,326.
**Long tail runs down to single digits** (smallest `RB_67424266` = 5);
`port_townsend` (341) sits mid-tail, not at the floor.

## Sites (distinct Dataset) per class
| Class | #sites |
|---|---|
| KW_SAR | 2 |
| KW_NRKW | 3 |
| KW_OKW | 6 |
| UndBio | 7 |
| KW_unknown | 10 |
| HW | 12 |
| KW_SRKW | 17 |
| AB | 19 |
| KW_TKW | 22 |

→ KW_SAR (2) and KW_NRKW (3) are the thin classes for grouped-by-deployment splits.

## Cost of the 8 kHz bandwidth cutoff
Overall: **3.8%** of all bounded boxes have `HighFreqHz > 8 kHz`. Per class:
| Class | % above 8 kHz |
|---|---|
| KW_SAR | 43.5 |
| KW_unknown | 12.2 |
| KW_OKW | 11.7 |
| KW_SRKW | 9.2 |
| UndBio | 7.5 |
| KW_TKW | 2.5 |
| AB | 1.5 |
| KW_NRKW | 0.2 |
| HW | 0.1 |

→ Most energy is < 8 kHz, so the DFO_CRP-driven 8 kHz cutoff keeps the main signal;
KW_SAR is the class most affected.

## Annotation crowding (boxes per file)
Across **13,084 files**: median **3**, mean **15.9**, max **713** boxes/file.
→ Many near-duplicate/harmonic boxes per file — the justification for merging boxes
into events and the box→window dedup in `build_event_windows`.

## Provider breakdown (drives the config, unlike Dataset)
| Provider | Count | Role in `configs/data.yaml` |
|---|---|---|
| DFO_CRP | 158,874 (76.5%) | 16 kHz recorder → **forces the 8 kHz shared bandwidth** |
| JASCO_VFPA | 12,517 | |
| DFO_WDLP | 10,408 | |
| UAF_NGOS | 10,113 | **held-out provider** (unseen-site test) |
| SIMRES | 4,018 | **sole strong provider** → only `background` source |
| SIO | 2,795 | |
| ONC | 2,706 | |
| OrcaSound | 2,398 | all boxes lack freq bounds |
| JASCO_VFPA_ONC | 2,078 | |
| SMRUConsulting | 1,667 | |

→ Every Stage-1 config decision (bandwidth, strong provider, held-out provider) is
**provider-based**, so provider counts matter more than the dataset table.

## Config decisions that fell out of Stage 1
- Hidden classes: near = `KW_OKW`, far = `UndBio`
- Held-out provider: `UAF_NGOS`
- Shared bandwidth: **8 kHz** (keep DFO_CRP + all providers)
- Strong providers (background source): `SIMRES` only
