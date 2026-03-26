# recsys-mlops

> End-to-end recommendation system with MLOps pipeline: Two-Tower model training, experiment tracking with MLflow, FastAPI serving, data validation, and CI/CD.

[![CI](https://github.com/Katherine-Deborah/recommendation-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Katherine-Deborah/recommendation-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Docker](https://img.shields.io/badge/docker-ready-blue)

---

## Quick Start

**Option A — local**
```bash
git clone https://github.com/Katherine-Deborah/recommendation-system
cd recsys-mlops
make install
make data       # downloads ~200MB from HuggingFace
make train
make serve      # API at http://localhost:8000/docs
```

**Option B — Docker (API + MLflow + Prometheus + Grafana)**
```bash
# Train first to produce artifacts/
make install && make data && make train

# Windows: set explicit artifacts path
set ARTIFACTS_PATH=C:/Users/<you>/Documents/ml-op/artifacts
docker-compose up --build
```

| Service | URL | Description |
|---------|-----|-------------|
| API | http://localhost:8000/docs | Swagger UI |
| MLflow | http://localhost:5000 | Experiment tracking |
| Prometheus | http://localhost:9090 | Metrics scraping |
| Grafana | http://localhost:3000 | Dashboard (admin/admin) |

---

## Architecture

```mermaid
flowchart LR
    A["Amazon Reviews<br/>Dataset"] --> B["data_validation.py<br/>Great Expectations"]
    B --> C["dataset.py<br/>Negative Sampling"]
    C --> D["train.py<br/>BPR Loss"]
    D --> E["MLflow<br/>Experiment Registry"]
    E --> F["artifacts/<br/>.pt + mappings"]
    F --> G["FastAPI<br/>api/main.py"]
    G --> H["/recommend<br/>/similar/:id<br/>/health"]
```

---

## Project Structure

```
recsys-mlops/
├── data/
│   ├── download.sh          # fetch Amazon Reviews 2023
│   └── README.md
├── src/
│   ├── config.py            # all hyperparams as a dataclass
│   ├── dataset.py           # PyTorch Dataset + negative sampling
│   ├── model.py             # TwoTowerModel + BPR loss
│   ├── train.py             # training loop + MLflow logging
│   ├── evaluate.py          # HR@K, NDCG@K, MRR
│   ├── inference.py         # load model, generate recs
│   └── data_validation.py   # data quality checks
├── api/
│   ├── main.py              # FastAPI app
│   ├── schemas.py           # Pydantic request/response models
│   └── dependencies.py      # model loading on startup
├── tests/
│   ├── test_model.py
│   ├── test_api.py
│   └── test_data.py
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
└── Makefile
```

---

## Dataset

857K reviews · 98K users · 26K items · 99.97% sparse · 1999–2023

![Rating Distribution](images/rating_distribution.png)
![Review Counts](images/review_counts_distribution.png)
![Reviews Over Time](images/reviews_over_time.png)

---

## Model

![Model Architecture](images/model_architecture.png)

**Two-Tower architecture** for scalable retrieval:

- **UserTower**: `Embedding → Linear → ReLU → Linear → L2-normalize`
- **ItemTower**: same structure
- **Similarity**: dot product of unit-norm embeddings (= cosine similarity)
- **Loss**: Bayesian Personalised Ranking (BPR) with in-batch negatives

**Evaluation protocol**: leave-one-out (last interaction = test, second-to-last = val).

---

## Results

Evaluated with leave-one-out protocol against all 26,355 items.

| Model | Embed Dim | LR | HR@10 | NDCG@10 | MRR | Best Epoch |
|-------|-----------|----|-------|---------|-----|------------|
| Random baseline | — | — | 0.0004 | 0.0002 | 0.0004 | — |
| Two-Tower v1 | 64 | 1e-3 | 0.0078 | 0.0035 | 0.0022 | 1 |
| Two-Tower v2 | 128 | 1e-3 | 0.0075 | 0.0036 | 0.0025 | 1 |
| **Two-Tower v3** | **64** | **3e-4 + scheduler** | **0.0187** | **0.0088** | **0.0059** | **38** |

v3 is **47x** above the random baseline on HR@10. Key findings:
- Lower LR (3e-4) + LR scheduler + 8 negatives beat v1 by **140%**
- Larger embed dim (v2) didn't help — the bottleneck was LR, not capacity
- Model was still improving at epoch 40 — would likely gain another 0.001–0.002 with more epochs

![Experiment Comparison](images/experiment_comparison.png)

---

## API Endpoints

![Swagger UI](images/swagger_ui.png)


| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Model version + status |
| `POST` | `/recommend` | Top-K recs for a user |
| `GET` | `/similar/{item_id}` | Similar items by embedding cosine |

**Example:**
```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "AHXY...", "top_k": 5}'
```

```json
{
  "user_id": "AHXY...",
  "recommendations": [
    {"item_id": "B07XYZ", "score": 0.921, "rank": 1},
    ...
  ],
  "model_version": "two-tower-v1",
  "latency_ms": 4.2
}
```

---

## Design Decisions

**Why Two-Tower over Matrix Factorisation?**
Two-Tower separates the user and item encoding paths, enabling pre-computation of all item embeddings at startup. At inference, a recommendation is a single matrix-vector product — O(1) regardless of catalogue size. MF requires a full re-factorisation to add new users or items.

**Why BPR loss over BCE?**
BPR directly optimises ranking (is the positive ranked above the negative?) rather than predicting an absolute rating. Recommendation is a ranking problem; BPR matches the actual objective. BCE treats all unobserved (user, item) pairs as negatives, which is noisy for implicit feedback data.

**Why time-based split over random split?**
Random split leaks future information: if a user's 2023 review is in train and their 2020 review is in test, the model "knows the future." Time-based leave-one-out evaluates how well the model predicts the *next* interaction — which is the actual production use-case.

**Why Great Expectations for validation?**
Embedding-level bugs (wrong ID mappings, off-by-one errors) are silent and hard to debug. Data validation runs before every training job and catches schema drift, null IDs, and out-of-range ratings at the source, not after hours of training.

---

## What I'd Do With More Time

- **Feature store (Feast)**: persist user interaction history for real-time feature retrieval and exclude-seen-items filtering
- **A/B testing framework**: shadow mode + statistical significance testing before promoting new model versions
- **Kubernetes deployment**: HPA for the API, separate MLflow on Postgres + S3
- **Prometheus + Grafana monitoring**: track recommendation diversity, coverage, latency p99
- **Online / incremental updates**: re-train item tower nightly on new reviews without full retraining
- **Sequential modelling**: replace static user embedding with a transformer over interaction history (SASRec / BERT4Rec)

---

## License

MIT
