PY ?= .venv/bin/python

.PHONY: install test lint replay baseline export assets bench drift sweep

install:
	python3.12 -m venv .venv
	.venv/bin/pip install -e ".[dev,onnx,export]"

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .
	.venv/bin/mypy

replay:
	.venv/bin/camlidar replay --gate baselines/baseline.json

baseline:
	.venv/bin/camlidar replay --write baselines/baseline.json

assets:
	mkdir -p assets
	curl -sSL -o assets/bus.jpg https://ultralytics.com/images/bus.jpg

export:
	.venv/bin/camlidar export

bench:
	.venv/bin/camlidar bench-onnx --model models/yolov8n.onnx --image assets/bus.jpg --runs 50

drift:
	.venv/bin/camlidar drift-demo

sweep:
	$(PY) scripts/sweep.py

figures:
	.venv/bin/python scripts/make_figures.py
