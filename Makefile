.PHONY: setup validate eval gate demo calibrate ui test lint fmt

PY ?= python

setup:
	$(PY) -m pip install -e ".[llm,dev]"

validate:         ## check the golden datasets
	$(PY) -m agenteval.cli validate datasets/manuals_v1.jsonl
	$(PY) -m agenteval.cli validate datasets/manuals_holdout_v1.jsonl

eval:             ## run the dev set against TARGET (default: built-in reference agent)
	$(PY) -m agenteval.cli run --target $${TARGET:-reference:baseline} --out runs/candidate.json --html

gate:             ## compare runs/candidate.json with the committed baseline
	$(PY) -m agenteval.cli gate --candidate runs/candidate.json --baseline baselines/reference_baseline.json

demo:             ## baseline vs a degraded agent through the release gate
	$(PY) -m agenteval.cli demo

calibrate:        ## judge agreement with human labels (JUDGE=rules|llm)
	$(PY) -m agenteval.cli calibrate --judge $${JUDGE:-rules}

ui:
	streamlit run ui/streamlit_app.py

test:
	$(PY) -m pytest -q --cov=agenteval --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

fmt:
	ruff check --fix . && ruff format .
