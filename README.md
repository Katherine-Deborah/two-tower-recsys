# recsys-mlops

> End-to-end movie recommendation system with an MLOps pipeline: Two-Tower retrieval model
> trained on MovieLens 25M, experiment tracking with MLflow, FastAPI serving with cold-start
> fallback, data validation, monitoring, and CI/CD.

[![CI](https://github.com/Katherine-Deborah/recommendation-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Katherine-Deborah/recommendation-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Docker](https://img.shields.io/badge/docker-ready-blue)

---

## Quick Start

**Option A — local**
```bash
git clone https://github.com/Katherine-Deborah/recommendation-system
cd recommendation-system
python3.12 -m venv .venv && source .venv/bin/activate
make install
make data        # downloads MovieLens 25M (~250MB) and converts to parquet
make baselines   # popularity + ALS reference numbers
make train       # full run; use `make train-smoke` for a quick pipeline check
make serve       # API at http://localhost:8000/docs
```

**Option B — Docker (API + MLflow + Prometheus + Grafana)**
```bash
# Train first to produce artifacts/
make install && make data && make train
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
    A["MovieLens 25M<br/>Ratings"] --> B["data_validation.py<br/>Quality checks"]
    B --> C["dataset.py<br/>Implicit feedback + 5-core<br/>+ negative sampling"]
    C --> D["train.py<br/>BPR Loss"]
    D --> E["MLflow<br/>Experiment Registry"]
    E --> F["artifacts/<br/>.pt + mappings + history"]
    F --> G["FastAPI<br/>api/main.py"]
    G --> H["/recommend<br/>/similar/:id<br/>/health"]
```

---

## Project Structure

```
recommendation-system/
├── data/
│   ├── download.sh          # fetch MovieLens 25M, convert to parquet
│   └── README.md
├── src/
│   ├── config.py            # all hyperparams as a dataclass
│   ├── dataset.py           # preprocessing, k-core filter, negative sampling
│   ├── model.py             # TwoTowerModel + BPR loss
│   ├── train.py             # training loop + MLflow logging
│   ├── evaluate.py          # vectorised HR@K, NDCG@K, MRR
│   ├── baselines.py         # popularity + ALS under the same protocol
│   ├── inference.py         # load model, generate recs
│   └── data_validation.py   # data quality checks (pandas-based)
├── api/
│   ├── main.py              # FastAPI app
│   ├── schemas.py           # Pydantic request/response models
│   └── dependencies.py      # model + history loading on startup
├── tests/
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── BUILD_LOG.md             # full change history + issues faced
└── Makefile
```

---

## Dataset

**MovieLens 25M** — 25M ratings, 162K users, 62K movies, 1995–2019.

The pipeline converts explicit ratings to implicit feedback (rating ≥ 4.0 = positive
interaction), then applies an iterative 5-core filter so every user and item has at
least 5 interactions. See `data/README.md` for schema and licensing.

---

## Model

**Two-Tower architecture** for scalable retrieval:

- **UserTower**: `Embedding → Linear → ReLU → Linear → L2-normalize`
- **ItemTower**: `[Embedding | multi-hot genre features] → Linear → ReLU → Linear →
  L2-normalize` — genres (from `movies.parquet`) are concatenated onto the ID embedding
  before the MLP, giving the item side a content signal ALS structurally can't use
- **Similarity**: dot product of unit-norm embeddings (= cosine similarity) at serving
  time; a learnable logit-scale (`TwoTowerModel.scale()`) rescales this *inside the BPR
  loss only*, CLIP/SimCLR-style — see Design Decisions
- **Loss**: Bayesian Personalised Ranking (BPR) with popularity-weighted sampled
  negatives (`item_count^0.75`, 4 negatives per positive by default)

**Evaluation protocol**: time-based leave-one-out — each user's last interaction is
test, second-to-last is validation, the rest is train. Metrics are computed against
the full item catalogue with known train positives masked.

---

## Results

Evaluated with the leave-one-out protocol against the full catalogue.
Baselines run under the *identical* evaluation code path as the neural model
(`src/baselines.py`) — a recommender that can't beat popularity isn't personalising.

Dataset after implicit-feedback conversion + 5-core filter: **160,770 users,
19,935 movies, 12.1M train interactions**.

| Model | HR@10 | NDCG@10 | MRR | Notes |
|-------|-------|---------|-----|-------|
| Random | 0.0005 | 0.0002 | 0.0001 | theoretical |
| Two-Tower (ID-only) | 0.0375 | 0.0175 | 0.0116 | superseded — see below |
| Two-Tower (+ learnable temperature) | 0.0578 | 0.0285 | 0.0197 | superseded — see below |
| **Two-Tower (+ temperature + genre features)** | **0.0596** | **0.0293** | **0.0203** | test set, best checkpoint (epoch 9/19, early-stopped) |
| Popularity | 0.0474 | 0.0238 | 0.0167 | strongest non-personalised baseline |
| ALS (implicit MF) | 0.0856 | 0.0426 | 0.0298 | matrix factorisation reference |

**The Two-Tower beats popularity, but still trails ALS by a real margin.** A first full
run of this architecture (HR@10 0.0375) lost to both baselines and converged after 2
epochs — see `BUILD_LOG.md` for the two training bugs fixed before that number was
trusted (an LR scheduler reacting to noisy validation HR@10, and uniform random negative
sampling that saturated BPR loss). Diagnosing *why* it still converged so early turned
up a third, architectural issue: both towers L2-normalise their output, so the BPR loss
saw scores bounded to `[-1, 1]` with no learnable temperature — a narrow logit range
caps how sharp a ranking loss can push scores apart. Adding a learnable logit-scale
(`TwoTowerModel.scale()`, CLIP/SimCLR-style, applied only inside the training loss) took
HR@10 from 0.0375 → 0.0578 (+54%), clearing the popularity bar for the first time.

Feeding multi-hot genre features into the item tower on top of that (`ItemTower`'s MLP
input is now `[ID embedding | genre one-hot]`) added a further, smaller gain: 0.0578 →
0.0596 (+3%). This is an honest result, not a rounding-friendly one: a 50K-user reduced-
scale diagnostic had suggested a much larger jump (+11% at that scale, still rising), but
the full 12.1M-interaction run converged to a far more modest improvement. The likely
explanation is that with enough interaction data, the ID embeddings already learn most of
what 19 coarse genre categories would tell the model — content features matter more
exactly where ID data is sparsest (long-tail items, cold start), which the leave-one-out
HR@10 metric on the full catalogue doesn't isolate. **The remaining ~30% gap to ALS is
real and unresolved**: ALS solves a global least-squares optimum over the full
interaction matrix every iteration; this Two-Tower learns from mini-batches of BPR
triplets, and coarse genre tags are a weak content signal compared to what richer item
features (text embeddings, cast/director, temporal features) or a fundamentally
different training signal (in-batch negatives, sequential modelling) could offer — see
*What I'd Do With More Time*. The previous iteration of this project (Amazon Video Games)
reported HR@10 = 0.0187 as "47× random" — which would have *lost* to popularity too,
just silently. Baselines exist precisely so a regression like that shows up in a table
instead of a headline, and an honest "still behind ALS" is worth more than a number that
doesn't hold up to scrutiny.

> Numbers regenerate via `make baselines` and `make train`
> (`artifacts/baseline_metrics.json`).

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Model version + status |
| `POST` | `/recommend` | Top-K recs for a user (excludes already-seen by default) |
| `GET` | `/recommend/{user_id}` | Same, REST-style |
| `GET` | `/similar/{item_id}` | Similar items by embedding cosine |

**Cold start**: unknown users receive the most popular items
(`"strategy": "popularity_fallback"`) instead of a 404.
**Exclude-seen**: the user's training history is loaded at startup and already-watched
movies are filtered out of recommendations (disable with `"exclude_seen": false`).

**Example:**
```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "42", "top_k": 5}'
```

```json
{
  "user_id": "42",
  "recommendations": [
    {"item_id": "318", "score": 0.921, "rank": 1, "title": "Shawshank Redemption, The (1994)"}
  ],
  "model_version": "two-tower-v1",
  "latency_ms": 4.2,
  "strategy": "model"
}
```

---

## Design Decisions

**Why Two-Tower over Matrix Factorisation?**
Two-Tower separates the user and item encoding paths, enabling pre-computation of all item
embeddings at startup. At inference, a recommendation is a single matrix-vector product.
The results table shows the honest cost of that flexibility today: this Two-Tower
(HR@10 0.0596, with a learnable temperature and genre features) beats popularity but
still trails ALS (0.0856), a much simpler model that solves a global least-squares
optimum over the full matrix each iteration. Content features closed only a small part
of that gap (see Results) — coarse genre tags are a weak signal next to what richer
content (text, cast) or a different training signal (in-batch negatives, sequential
modelling) could offer. The real argument for Two-Tower over MF isn't a win on today's
numbers: it's that the architecture has open slots (the item tower's feature input,
the training loss) that a fixed ALS factor matrix structurally doesn't, and this project
demonstrates using two of them (temperature, content features) without yet closing the
gap — an honest, in-progress case for the architecture rather than a finished one.

**Why a learnable temperature on the similarity score?**
Both towers L2-normalise their output (for a stable, bounded similarity metric), which
means the raw BPR loss saw scores in `[-1, 1]` with no way to sharpen that range. This is
the same problem CLIP and SimCLR solve with a learned logit-scale: multiply the bounded
cosine score by a trainable scalar *inside the loss only* (embeddings themselves stay
unit-norm for serving/`/similar`). Letting the model learn its own temperature — instead
of a permanently narrow, fixed range — was worth +54% HR@10 on its own (0.0375 → 0.0578),
and fixed the early-plateau training curve that a first full run showed.

**Why genre features, and why the gain was smaller than expected?**
The item tower concatenates a multi-hot genre vector (19 categories, from
`movies.parquet`) onto the ID embedding before its MLP — content ALS has no channel for
at all. A 50K-user reduced-scale diagnostic showed a large gain (+11%, still rising), but
the full run only improved HR@10 by +3% (0.0578 → 0.0596). Documenting this honestly
rather than only reporting the promising diagnostic: coarse genre tags likely help most
exactly where ID embeddings are weakest (sparse, long-tail items), a regime a smaller
subsample overweights relative to the full catalogue. Richer content (text/plot
embeddings, cast) is the more likely next lever, not just more genre engineering.

**Why BPR loss over BCE?**
BPR directly optimises ranking (is the positive ranked above the negative?) rather than
predicting an absolute rating. Recommendation is a ranking problem; BPR matches the actual
objective. BCE treats all unobserved (user, item) pairs as negatives, which is noisy for
implicit feedback data.

**Why implicit feedback (rating ≥ 4) instead of predicting ratings?**
The production task is "what will this user watch and enjoy next", not "predict the star
rating". Thresholding at 4.0 keeps only clear positive signals; the trade-off is discarding
~50% of the data, including negative preference information a ranking model could use.

**Why time-based split over random split?**
Random split leaks future information: if a user's 2015 rating is in train and their 2010
rating is in test, the model "knows the future". Time-based leave-one-out evaluates how
well the model predicts the *next* interaction — the actual production use-case.

**Why popularity and ALS baselines?**
A random baseline makes any model look good. Popularity is the honest bar: it needs no
personalisation and is extremely strong under leave-one-out evaluation. ALS is the classic
collaborative-filtering reference. Both run through the exact same evaluation code as the
neural model, so the comparison cannot silently drift.

**Why lightweight pandas validation instead of a framework?**
Eight explicit checks (nulls, ranges, duplicates, dtypes, row counts) cover the failure
modes that actually corrupt embedding training, run in milliseconds, and have zero heavy
dependencies. A framework like Great Expectations earns its weight when checks must be
shared across teams and data sources — not yet true here.

---

## What I'd Do With More Time

- **Richer content features**: genre features (done — 19 categories, +3% HR@10) were a
  weak signal; text/plot embeddings or cast/director metadata are the more likely lever
  to meaningfully close the ALS gap, plus better item cold-start and long-tail coverage
- **In-batch negatives**: score each positive against every other item in its batch
  (~1023 free negatives vs. the current 4 pool-sampled ones) instead of extra forward
  passes — the standard industrial two-tower training signal, untried here
- **Sequential modelling**: replace static user embedding with a transformer over
  interaction history (SASRec / BERT4Rec)
- **ANN retrieval (FAISS/Qdrant)**: brute-force scoring is fine at 20K items; ANN is the
  path to 10M-item catalogues
- **Two-stage retrieve-then-rank**: Two-Tower retrieves 200 candidates, a cross-feature
  ranker reorders
- **A/B testing framework**: shadow mode + statistical significance testing before
  promoting model versions
- **Drift monitoring**: embedding drift + recommendation diversity panels in Grafana

---

## License

MIT
