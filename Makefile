.PHONY: install data train serve test lint docker-up docker-down clean

# ── Setup ──────────────────────────────────────────────────────────────────────

install:
	pip install -r requirements.txt

# ── Data ───────────────────────────────────────────────────────────────────────

data:
	bash data/download.sh

# ── Training ───────────────────────────────────────────────────────────────────

train:
	python -m src.train

train-smoke:
	python -m src.train --sample-users 10000 --epochs 3 --model-name two-tower-smoke

train-exp2:
	python -m src.train --embed-dim 128 --hidden-dim 256 --lr 3e-4 --neg-samples 8 --model-name two-tower-v2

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
	python -m src.plot_curves

mlflow-ui:
	mlflow ui --host 0.0.0.0 --port 5000

# ── Cleanup ────────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache
