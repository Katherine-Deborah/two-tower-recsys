# Results, design decisions and future work

Moved out of the README to keep it short. Overview: [README](../README.md). Full change history: [BUILD_LOG](../BUILD_LOG.md).

## Results

Evaluated with the chronological evaluation split against the full catalogue.
Baselines run under the *identical* evaluation code path as the neural model
(`../src/baselines.py`) — a recommender that can't beat popularity isn't personalising.

Dataset after implicit-feedback conversion + 5-core filter: **160,770 users,
19,935 movies, 12.1M train interactions**.

![Test HR@10 by model](../images/results_hr10.png)

| Model | HR@10 | NDCG@10 | MRR | Notes |
|-------|-------|---------|-----|-------|
| Random | 0.0005 | 0.0002 | 0.0001 | theoretical |
| Two-Tower (ID-only, BPR) | 0.0375 | 0.0175 | 0.0116 | superseded — see below |
| Two-Tower (+ learnable temperature) | 0.0578 | 0.0285 | 0.0197 | superseded — see below |
| Two-Tower (+ temperature + genre features) | 0.0596 | 0.0293 | 0.0203 | superseded — see below |
| Popularity | 0.0474 | 0.0238 | 0.0167 | strongest non-personalised baseline |
| ALS (implicit MF, tuned) | 0.0927 | 0.0458 | 0.0318 | alpha 5, regularization 1.0, picked on validation |
| Two-Tower (+ in-batch negatives) | 0.0883 | 0.0435 | 0.0301 | epoch 18/20; below tuned ALS |
| **Two-Tower (+ watch-history user tower)** | **0.1409** | **0.0722** | **0.0515** | test set, best checkpoint (epoch 20/20) |

**The final model beats every baseline, including tuned ALS, by 52% on HR@10.** It took five
iterations, and the weaker results are reported above rather than hidden. ALS was first run at
its default settings (0.0856), which the in-batch model appeared to beat. A 12-setting search
over `alpha` and regularization (`artifacts/als_tuning.json`) lifted ALS to 0.0927, so that
earlier win did not hold. Only the watch-history model clears the tuned baseline.

The first full run (HR@10 0.0375) lost to *both* baselines and converged after 2 epochs —
see `BUILD_LOG.md` for the two training bugs fixed before that number was trusted (an LR
scheduler reacting to noisy validation HR@10, and uniform random negative sampling that
saturated BPR loss). Diagnosing why it still converged early turned up an architectural
issue: both towers L2-normalise their output, so the loss saw scores bounded to `[-1, 1]`
with no learnable temperature. A CLIP/SimCLR-style learnable logit-scale (applied only
inside the training loss) took HR@10 to 0.0578 (+54%), clearing popularity. Genre
features in the item tower added a modest +3% (0.0596) — honestly reported after a
reduced-scale diagnostic had suggested +11%.

**Replacing per-example sampled negatives with in-batch negatives** was the step that brought
the model close to ALS: a sampled-softmax loss where every other positive in a 1024-batch serves
as a negative. Two details matter: a **logQ correction** (Yi et al., 2019) subtracts each item's
log sampling probability so popular items aren't over-penalised as negatives, and
**duplicate-item masking** prevents an item that appears twice in a batch from being scored as
its own negative. HR@10: 0.0596 → **0.0883** (+48%).

The largest single gain came from **giving the user tower the watch history**. The
evaluation asks what a user watches *next*, but a user tower that is only an ID lookup
weighs a movie watched years ago the same as one watched yesterday. Concatenating the
mean embedding of the user's last 20 watched movies onto the ID embedding took HR@10
from 0.0883 to **0.1409** (+60%; +52% over tuned ALS), with NDCG@10 and MRR up 66% and 71% on the previous model.
Each training example sees only the movies watched before its target, so the target
never leaks into its own input. Two caveats: this is a single run with one seed, and the
earlier rows were not re-run alongside it. Tag-genome relevance scores in the item tower
(`--genome`) were tried in the same session and added nothing measurable (see
`BUILD_LOG.md`).

![Validation HR@10 across runs](../images/experiment_comparison.png)

> This comparison covers the earlier runs only; the watch-history run is charted below.

The previous iteration of this project (Amazon Video Games) reported HR@10 = 0.0187 as
"47× random" — which would have *lost* to popularity, just silently. Baselines exist
precisely so a regression like that shows up in a table instead of a headline; the same
evaluation discipline that exposed three generations of losing models is what makes the
final win credible.

![Training curves](../images/training_curves.png)

> Numbers regenerate via `make baselines`, `make train-inbatch` and
> `python -m src.train --inbatch --history-len 20`; figures via
> `make plot` (`artifacts/baseline_metrics.json`, MLflow run history).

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

## Design Decisions

**Why Two-Tower over Matrix Factorisation?**
Two-Tower separates the user and item encoding paths, enabling pre-computation of all item
embeddings at startup. At inference, a recommendation is a single matrix-vector product.
For four model generations the results table showed the honest cost of that flexibility: the
Two-Tower trailed ALS, a much simpler model. The architecture's advantage is its open slots
(tower inputs and training loss), and the watch-history input is what finally cashed that in.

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
variant.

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

**Why a chronological split over a random split?**
Random split leaks future information: if a user's 2015 rating is in train and their 2010
rating is in test, the model "knows the future". Chronological evaluation split evaluates how
well the model predicts the *next* interaction — the actual production use-case.

**Why popularity and ALS baselines?**
A random baseline makes any model look good. Popularity is the honest bar: it needs no
personalisation and is extremely strong under chronological evaluation split. ALS is the classic
collaborative-filtering reference. Both run through the exact same evaluation code as the
neural model, so the comparison cannot silently drift.

**Why lightweight pandas validation instead of a framework?**
Eight explicit checks (nulls, ranges, duplicates, dtypes, row counts) cover the failure
modes that actually corrupt embedding training, run in milliseconds, and have zero heavy
dependencies. A framework like Great Expectations earns its weight when checks must be
shared across teams and data sources — not yet true here.

**Why filter similar movies by genre?**
Nearest neighbours in the learned space reflect who watched what, so The Matrix returned
American Beauty. `/similar` now keeps only items whose genre overlap (Jaccard) with the query is
at least 0.5, still ordered by cosine similarity. This is a hand-written rule, not something the
model learned. It was judged by eye on a few titles and does not affect HR@10.

## Future work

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
