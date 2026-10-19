# Thin wrappers around the stage scripts. All logic lives in src/dis and scripts/.
.PHONY: setup test lint stage1 stage2 stage3 stage4 stage5 stage6 stage7

PY ?= python

setup:
	$(PY) -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

# Each stage target runs its script(s) with the default config. Scripts are
# idempotent (skip existing outputs unless --force).
stage1:
	$(PY) scripts/s1_fetch_annotations.py --config configs/data.yaml
	$(PY) scripts/s1_explore.py --config configs/data.yaml

stage2:
	$(PY) scripts/s2_select_and_download.py --config configs/data.yaml
	$(PY) scripts/s2_build_windows.py --config configs/data.yaml
	$(PY) scripts/s2_cache_features.py --config configs/features.yaml

stage3:
	$(PY) scripts/s3_embed_perch.py --config configs/features.yaml
	$(PY) scripts/evaluate.py --config configs/eval.yaml --embeddings data/embeddings/perch.npz

stage4:
	$(PY) scripts/s4_train_supervised.py --config configs/train/supervised.yaml

stage5:
	$(PY) scripts/s5_train_simclr.py --config configs/train/simclr.yaml

# Stage 6 is a validation/comparison step with no new script.
stage6:
	@echo "Stage 6: compare SimCLR setup against PAM-SimCLR choices (see CLAUDE.md section 7)."

stage7:
	$(PY) scripts/s7_train_biosite.py --config configs/train/biosite.yaml
