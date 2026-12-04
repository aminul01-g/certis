.PHONY: install data index predict calibrate evaluate test lint typecheck format serve docker results clean

PY := .venv/bin/python
RUN := env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy PYTHONPATH=src $(PY)

install:
	uv sync --python 3.12

data:
	$(RUN) -m scripts.build_dataset

index:
	$(RUN) -m scripts.build_index

predict:
	$(RUN) -m scripts.run_predictions

calibrate:
	$(RUN) -m scripts.calibrate

evaluate:
	$(RUN) -m scripts.evaluate

# Full pipeline from a clean checkout. Downloads ~50 MB of data and ~700 MB of
# model weights; the reader pass is the slow part (~25 min on 12 CPU cores).
results: data index predict calibrate evaluate

test:
	$(RUN) -m pytest tests/ -m "not slow and not integration" -q

test-all:
	$(RUN) -m pytest tests/ -q

lint:
	.venv/bin/ruff check src tests scripts

format:
	.venv/bin/ruff format src tests scripts

typecheck:
	.venv/bin/mypy src/certis

serve:
	$(RUN) -m uvicorn certis.api.main:app --host 0.0.0.0 --port 8000

docker:
	docker build -t certis:local .
	docker run --rm -p 7860:7860 certis:local

clean:
	rm -rf artifacts/pools results/metrics.json results/RESULTS.md
