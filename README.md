# Two Tower Movie Recommendation System

> End-to-end movie recommendation system with an MLOps pipeline: Two-Tower retrieval model
> trained on MovieLens 25M that **beats an ALS matrix-factorisation baseline** (test HR@10
> 0.1409 vs 0.0856), experiment tracking with MLflow, FastAPI serving with cold-start
> fallback, data validation, monitoring, and CI/CD.

[![CI](https://github.com/Katherine-Deborah/two-tower-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/Katherine-Deborah/two-tower-recsys/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Docker](https://img.shields.io/badge/docker-ready-blue)

**🚀 [Try the live demo on Hugging Face Spaces](https://huggingface.co/spaces/ahohpotato/two-tower-recsys)** — recommend for a real user or find similar movies, no setup required.

---

## Quick Start

**Option A — local**
```bash
git clone https://github.com/Katherine-Deborah/two-tower-recsys
cd two-tower-recsys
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
    C --> D["train.py<br/>Sampled-softmax, in-batch negatives"]
    D --> E["MLflow<br/>Experiment Registry"]
    E --> F["artifacts/<br/>.pt + mappings + history"]
    F --> G["FastAPI<br/>api/main.py"]
    G --> H["/recommend<br/>/similar/:id<br/>/health"]
```

---

## Project Structure

```
two-tower-recsys/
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
│   ├── benchmark.py         # /recommend latency benchmark (p50/p95/p99)
│   └── data_validation.py   # data quality checks (pandas-based)
├── api/
│   ├── main.py              # FastAPI app
│   ├── schemas.py           # Pydantic request/response models
│   └── dependencies.py      # model + history loading on startup
├── demo/                    # self-contained Gradio demo (Hugging Face Spaces)
├── notebooks/eda.ipynb      # MovieLens 25M exploratory analysis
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

- **UserTower**: `[Embedding | mean embedding of the last 20 watched movies] → Linear →
  ReLU → Linear → L2-normalize` — the watch-history half (`--history-len 20`) reuses the
  item tower's ID embeddings, and each training example only sees movies watched
  *before* its target
- **ItemTower**: `[Embedding | multi-hot genre features] → Linear → ReLU → Linear →
  L2-normalize` — genres (from `movies.parquet`) are concatenated onto the ID embedding
  before the MLP, giving the item side a content signal ALS structurally can't use
- **Similarity**: dot product of unit-norm embeddings (= cosine similarity) at serving
  time; a learnable logit-scale (`TwoTowerModel.scale()`) rescales this *inside the
  training loss only*, CLIP/SimCLR-style — see Design Decisions
- **Loss**: sampled softmax over **in-batch negatives** — every other positive in a
  1024-batch serves as a negative (~1023 free negatives per positive), with logQ
  popularity correction and duplicate-item masking. A BPR path with
  popularity-weighted sampled negatives (`item_count^0.75`) is kept for ablation
  (`use_inbatch_negatives=False`)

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

![Test HR@10 by model](images/results_hr10.png)

| Model | HR@10 | NDCG@10 | MRR | Notes |
|-------|-------|---------|-----|-------|
| Random | 0.0005 | 0.0002 | 0.0001 | theoretical |
| Two-Tower (ID-only, BPR) | 0.0375 | 0.0175 | 0.0116 | superseded — see below |
| Two-Tower (+ learnable temperature) | 0.0578 | 0.0285 | 0.0197 | superseded — see below |
| Two-Tower (+ temperature + genre features) | 0.0596 | 0.0293 | 0.0203 | superseded — see below |
| Popularity | 0.0474 | 0.0238 | 0.0167 | strongest non-personalised baseline |
| ALS (implicit MF) | 0.0856 | 0.0426 | 0.0298 | matrix factorisation reference |
| Two-Tower (+ in-batch negatives) | 0.0883 | 0.0435 | 0.0301 | first model past ALS (epoch 18/20) |
| **Two-Tower (+ watch-history user tower)** | **0.1409** | **0.0722** | **0.0515** | test set, best checkpoint (epoch 20/20) |

> The bar chart above predates the watch-history run and does not include it yet.

**The final model beats every baseline, including ALS — but it took five iterations to
get there, and the intermediate losses are reported above rather than hidden.**

The first full run (HR@10 0.0375) lost to *both* baselines and converged after 2 epochs —
see `BUILD_LOG.md` for the two training bugs fixed before that number was trusted (an LR
scheduler reacting to noisy validation HR@10, and uniform random negative sampling that
saturated BPR loss). Diagnosing why it still converged early turned up an architectural
issue: both towers L2-normalise their output, so the loss saw scores bounded to `[-1, 1]`
with no learnable temperature. A CLIP/SimCLR-style learnable logit-scale (applied only
inside the training loss) took HR@10 to 0.0578 (+54%), clearing popularity. Genre
features in the item tower added a modest +3% (0.0596) — honestly reported after a
reduced-scale diagnostic had suggested +11%.

The step that closed the ALS gap was **replacing per-example sampled negatives with
in-batch negatives**: a sampled-softmax loss where every other positive in a 1024-batch
serves as a negative, giving ~1023 hard, popularity-distributed negatives per positive
at no extra forward-pass cost — the standard industrial two-tower training signal
(YouTube/Google retrieval). Two details matter: a **logQ correction** (Yi et al., 2019)
subtracts each item's log sampling probability so popular items aren't over-penalised as
negatives, and **duplicate-item masking** prevents an item that appears twice in a batch
from being scored as its own negative. HR@10: 0.0596 → **0.0883** (+48%), past ALS on
all three metrics — decisively on HR@10 (+3.2%), narrowly on NDCG@10 and MRR.

The largest single gain came from **giving the user tower the watch history**. The
evaluation asks what a user watches *next*, but a user tower that is only an ID lookup
weighs a movie watched years ago the same as one watched yesterday. Concatenating the
mean embedding of the user's last 20 watched movies onto the ID embedding took HR@10
from 0.0883 to **0.1409** (+60%; +65% over ALS), with NDCG@10 and MRR up 66% and 71%.
Each training example sees only the movies watched before its target, so the target
never leaks into its own input. Two caveats: this is a single run with one seed, and the
earlier rows were not re-run alongside it. Tag-genome relevance scores in the item tower
(`--genome`) were tried in the same session and added nothing measurable (see
`BUILD_LOG.md`).

![Validation HR@10 across runs](images/experiment_comparison.png)

The previous iteration of this project (Amazon Video Games) reported HR@10 = 0.0187 as
"47× random" — which would have *lost* to popularity, just silently. Baselines exist
precisely so a regression like that shows up in a table instead of a headline; the same
evaluation discipline that exposed three generations of losing models is what makes the
final win credible.

![Training curves](images/training_curves.png)

> Numbers regenerate via `make baselines`, `make train-inbatch` and
> `python -m src.train --inbatch --history-len 20`; figures via
> `make plot` (`artifacts/baseline_metrics.json`, MLflow run history).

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

### Serving latency

Measured end-to-end (HTTP round-trip, real user IDs, exclude-seen on) against the full
160K-user / 20K-item model with `python -m src.benchmark`, on an Apple-silicon laptop:

| Requests | Concurrency | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|---|
| 300 | 1 | 364 req/s | 2.7 ms | 3.2 ms | 3.5 ms |
| 1000 | 16 | 412 req/s | 38.1 ms | 47.4 ms | 97.4 ms |

Single-request latency is ~3 ms (one matrix-vector product over pre-computed item
embeddings + top-K). Under 16 concurrent clients the single uvicorn worker saturates at
~410 req/s and latency becomes queueing-dominated — the standard scaling path is more
workers, then ANN retrieval (see below).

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
For three model generations the results table showed the honest cost of that flexibility:
the Two-Tower trailed ALS, a much simpler model that solves a global least-squares optimum
over the full matrix each iteration. The argument made then was that the architecture has
open slots (the item tower's feature input, the training loss) that a fixed ALS factor
matrix structurally doesn't — and the final iteration cashed that argument in: switching
the training signal to in-batch sampled softmax (a change that is *only possible because*
the loss is an open slot) pushed the Two-Tower past ALS on all three metrics. Content
features (genres) and the learnable temperature each contributed along the way.

**Why in-batch negatives over sampled BPR?**
With ~20K items, any fixed number of per-example sampled negatives is a weak training
signal: 4 negatives per positive means the model compares each positive against a
vanishing fraction of the catalogue, and even popularity-weighted sampling saturates on
"easy" comparisons. In-batch negatives turn every batch into a 1024-way classification
problem — each positive is scored against 1023 other users' positives, which are
popularity-distributed (hard by construction) and cost nothing extra to embed. Two
standard corrections make it work: logQ correction (subtract `log q_j` from each item's
logit, else popular items are over-penalised for appearing as negatives so often) and
duplicate masking (a popular item appearing as two rows' positive in one batch must not
be scored as its own negative). Result: +48% HR@10 over the best sampled-negative
variant, and the first win over ALS.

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

**Why a ranking loss over BCE?**
Both training paths (sampled softmax and the BPR ablation) directly optimise ranking —
is the positive scored above the negatives? — rather than predicting an absolute rating.
Recommendation is a ranking problem; the loss should match the actual objective. BCE
treats all unobserved (user, item) pairs as independent negatives, which is noisy for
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
  weak signal, and tag-genome scores showed no measurable gain in a reduced-scale
  diagnostic; text/plot embeddings or cast/director metadata are the remaining lever
  for item cold-start and long-tail coverage
- **Sequential modelling**: the user tower now averages the last 20 watched movies
  (done — +60% HR@10), which ignores their order; a transformer over the history
  (SASRec / BERT4Rec) is the next step, as is tuning the window length
- **Fresher test-time history**: at test time the history stops at the user's last
  training movie and leaves out the validation movie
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
