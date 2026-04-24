SEASON ?= 2026
CUTOFF ?= $(shell date +%Y-%m-%d)
PYTHON = python

.PHONY: install fetch-current process train predict predict-current audit snapshot

install:
	pip install -e .

fetch-current:
	$(PYTHON) scripts/fetch_current_year.py --season $(SEASON) --cutoff $(CUTOFF)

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
