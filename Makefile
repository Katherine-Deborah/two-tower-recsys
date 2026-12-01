.PHONY: install data train serve test lint docker-up docker-down clean demo

# ── Setup ──────────────────────────────────────────────────────────────────────

install:
	pip install -r requirements.txt

# ── Data ───────────────────────────────────────────────────────────────────────

data:
	bash data/download.sh

# ── Training ───────────────────────────────────────────────────────────────────

train:
	python -m src.train --inbatch --history-len 20

train-smoke:
	python -m src.train --sample-users 10000 --epochs 3 --model-name two-tower-smoke

train-inbatch:
	python -m src.train --inbatch

baselines:
	python -m src.baselines

# ── Serving ────────────────────────────────────────────────────────────────────

serve:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# ── Testing ────────────────────────────────────────────────────────────────────

test:
	pytest tests/ -v --tb=short

# ── Lint ───────────────────────────────────────────────────────────────────────

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .

# ── Docker ─────────────────────────────────────────────────────────────────────

docker-up:
	docker-compose up --build

docker-down:
	docker-compose down

# ── MLflow UI ──────────────────────────────────────────────────────────────────

plot:
	python -m scripts.plot_curves

mlflow-ui:
	mlflow ui --host 0.0.0.0 --port 5000

# ── Cleanup ────────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache

# ── Demo ───────────────────────────────────────────────────────────────────────

# Copy the shared model code into demo/ so the Space folder is self-contained.
# Run before uploading demo/ to Hugging Face.
demo:
	mkdir -p demo/src
	cp src/model.py src/inference.py src/utils.py demo/src/
	touch demo/src/__init__.py
