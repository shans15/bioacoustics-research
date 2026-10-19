# dis-bioacoustics

Disentangled self-supervised learning for marine novelty detection (FAU DIS).

**Research question.** Does a self-supervised encoder trained to separate *what made a
sound* (biology) from *how it was recorded* (site, hydrophone, gain) detect **unknown**
marine sounds, and hold up at **unseen sites**, better than (a) Google's Perch 2.0 and
(b) a plain single-embedding SimCLR encoder?

See [`CLAUDE.md`](./CLAUDE.md) for the full project spec. This is the authoritative
source for structure, data contracts, and what to build when.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
make setup            # pip install -e ".[dev]"
cp .env.example .env  # set DIS_DATA_ROOT if not ./data
make test             # contracts (many are expected to fail until stubs are implemented)
```

On Colab, run `notebooks/00_colab_setup.ipynb` first: it mounts Drive, sets
`DIS_DATA_ROOT=/content/drive/MyDrive/dis/data`, clones the repo and `pip install -e .`.

## Pipeline

Run one stage at a time. Each stage has a gate (see `CLAUDE.md` section 7) that must
pass before moving on. Scripts are idempotent — pass `--force` to recompute.

| Stage | Make target | What it does |
|---|---|---|
| 1 Explore | `make stage1` | Fetch + explore annotations; fill `configs/data.yaml` |
| 2 Windows | `make stage2` | Build the frozen `windows.parquet` + feature caches |
| 3 Baseline | `make stage3` | Perch 2.0 embeddings → metrics |
| 4 Supervised | `make stage4` | Supervised sanity-check encoder |
| 5 SimCLR | `make stage5` | Plain single-embedding SSL baseline |
| 6 Validate | `make stage6` | Compare against PAM-SimCLR choices |
| 7 Bio/site | `make stage7` | Disentangled two-head encoder + full comparison |

Run the per-stage test markers alongside: `pytest -m stage2`, etc.

## Status

Scaffold only. Plumbing (`paths`, `config`, `utils`, `data/gcs`, `data/schema`) is
implemented; research logic (models, losses, training, metrics, windowing,
augmentations) is left as typed stubs raising `NotImplementedError` for the owner to
implement stage by stage. See `CLAUDE.md` section 9.
