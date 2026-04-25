SEASON ?= 2026
CUTOFF ?= $(shell date +%Y-%m-%d)
# Set SKIP_PLAYOFFS=1 to pass --skip-playoffs (e.g. before playoffs end)
SKIP_PLAYOFFS ?= 0
# Set FORCE=1 to pass --force (override stale-data warning)
FORCE ?= 0
PYTHON = python

# Build optional flag strings from the convenience variables above.
_SKIP_FLAG  = $(if $(filter 1,$(SKIP_PLAYOFFS)),--skip-playoffs,)
_FORCE_FLAG = $(if $(filter 1,$(FORCE)),--force,)

.PHONY: install fetch-current process train predict predict-current audit snapshot

install:
	pip install -e .

fetch-current:
	$(PYTHON) scripts/fetch_current_year.py --season $(SEASON) --cutoff $(CUTOFF) $(_SKIP_FLAG) $(_FORCE_FLAG)

process:
	$(PYTHON) -m nba_predictor_v2.features.build_dataset

train:
	$(PYTHON) -m nba_predictor_v2.models.lgbm_winner

predict:
	$(PYTHON) -m nba_predictor_v2.predict.bracket_simulator --season $(SEASON)

predict-current: fetch-current process train predict

audit:
	$(PYTHON) scripts/audit_feature_coverage.py

snapshot:
	$(PYTHON) scripts/snapshot_baseline.py
