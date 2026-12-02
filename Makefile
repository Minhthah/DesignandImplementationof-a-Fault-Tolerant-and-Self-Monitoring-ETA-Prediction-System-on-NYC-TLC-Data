.PHONY: help setup up down ingest features train evaluate test score serve monitor all

ifneq ($(wildcard .venv/Scripts/python.exe),)
	PYTHON := .venv/Scripts/python.exe
else ifneq ($(wildcard .venv/bin/python),)
	PYTHON := .venv/bin/python
else
	PYTHON := uv run python
endif

help:
	@echo "NYC TLC MLOps System - Available targets:"
	@echo "  make setup    - Sync Python 3.12 virtual environment with uv"
	@echo "  make up       - Start MLflow, Prefect, and Monitoring Dashboard via Docker Compose"
	@echo "  make ingest   - Download, validate/quarantine NYC TLC data & build leak-free DuckDB features"
	@echo "  make train    - Train LightGBM model on 2024-01 time split & run Champion-Challenger gate"
	@echo "  make test     - Run pytest suite & Google ML Test Score audit"
	@echo "  make serve    - Start fault-tolerant LitServe + FastAPI inference API on :8000"
	@echo "  make monitor  - Run Evidently AI + NannyML DLE delayed-label drift analysis"
	@echo "  make all      - Run full local pipeline: ingest -> train -> test -> monitor"

setup:
	python -m uv sync --python 3.12

up:
	docker compose up -d
	@echo "MLflow UI:            http://localhost:5000"
	@echo "Prefect UI:           http://localhost:4200"
	@echo "Monitoring Dashboard: http://localhost:8501"

down:
	docker compose down

ingest:
	$(PYTHON) -m src.pipelines.ingest_validate --months 2024-01 2024-02 2024-03
	$(PYTHON) -m src.pipelines.feature_builder --months 2024-01 2024-02 2024-03

features:
	$(PYTHON) -m src.pipelines.feature_builder --months 2024-01 2024-02 2024-03

train:
	$(PYTHON) -m src.training.train
	$(PYTHON) -m src.training.evaluate_gate

evaluate:
	$(PYTHON) -m src.training.evaluate_gate

test:
	$(PYTHON) -m pytest
	$(PYTHON) -m src.monitoring.ml_test_scorer

score:
	$(PYTHON) -m src.monitoring.ml_test_scorer

serve:
	$(PYTHON) -m src.serving.server

monitor:
	$(PYTHON) -m src.monitoring.drift_monitor

all: ingest train test monitor
