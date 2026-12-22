# Build Log

A running record of every change made to this project, why it was made, and what broke along the way.
Newest entries at the bottom of each section. The **Issues I Faced** section at the end is portfolio material —
concrete problems and how they were solved.

---

## 2026-07-06 — Tier 1 fixes + dataset switch to MovieLens 25M

### Context

A full project review found the bones solid (Two-Tower + BPR, MLflow, FastAPI, monitoring, CI) but
identified defects that would fail scrutiny in an ML-engineer interview:

1. **Quick Start was broken** — `data/download.sh` saved `reviews.parquet` but `Config.data_path`
   expected `reviews_5core.parquet`. A fresh clone could not train.
2. **CI never ran on pushes** — workflow triggered on `main`, repo default branch is `master`.
3. **README claimed Great Expectations** — validation was actually hand-rolled pandas checks;
   `great-expectations` sat unused in requirements.
4. **README claimed "in-batch negatives"** — code uses uniformly *sampled* negatives.
5. **`/recommend` could return items the user already interacted with** — `exclude_items` existed
   in `inference.recommend()` but the API never passed it (no user history at serving time).
6. **No popularity or ALS baseline** — only a random baseline, which is a strawman. Popularity is
   the honest bar for leave-one-out evaluation.
7. **Unknown users got a 404** — no cold-start fallback.
8. **`train.py` crashed if HR\@10 never improved** — `best_state` stayed `None`.
9. **Evaluation was a per-user Python loop** — ~98K users × 26K items scored one user at a time.
10. **Users with <3 interactions got random embeddings** — mappings were built *before* the
    interaction-count filter, so the model allocated (and served) untrained embeddings.

### Decision: switch dataset from Amazon Video Games → MovieLens 25M

Goal changed from recommending video games to movies/TV. MovieLens 25M chosen over a
TMDB-style metadata dataset because collaborative filtering **requires user–item interactions**
(who rated what, when) — TMDB-style datasets are rich in *content* metadata (cast, genres,
directors) but have no interaction log to learn from. MovieLens gives 25M ratings with
timestamps (needed for the time-based leave-one-out split) and is the standard published
benchmark, so results are comparable to literature. TMDB metadata remains a great Tier 2
addition: feed genres/cast into the item tower as content features to fix item cold-start.

### Changes

**Environment**
- Installed Python 3.12 via Homebrew (machine only had system Python 3.9; project requires 3.11+),
  created `.venv`, installed all requirements.
- Added `implicit` (ALS baseline), `scipy`, `pyarrow` to requirements; removed unused
  `great-expectations` and `datasets`.

**Dataset switch (`data/download.sh`, `data/README.md`, `src/config.py`, `src/dataset.py`)**
- `download.sh` now fetches MovieLens 25M via curl, unzips, and converts `ratings.csv` /
  `movies.csv` to parquet with normalised column names (`user_id`, `item_id`, `rating`,
  `timestamp`). This also fixes the original broken-path defect: the script and
  `Config.data_path` now agree by construction.
- `load_and_preprocess` converts explicit ratings to implicit feedback (`rating >= 4.0`
  = positive), dedupes, then applies an **iterative k-core filter** (users AND items with
  ≥ 5 interactions, floor of 3 so leave-one-out is always valid). Filtering happens
  **before** ID mappings are built — previously users with < 3 interactions got embedding
  rows that were never trained but were still served by the API.
- Added `sample_users` config + `--sample-users` CLI flag for fast pipeline smoke-tests.
- Kept movie titles (`movies.parquet`) and threaded them through to API responses.

**Evaluation (`src/evaluate.py`)**
- Rewrote the per-user Python loop as a **vectorised, batched** evaluation:
  one matmul per batch of users, rank of the target computed as
  `1 + count(scores > target_score)` — no per-user topk, no per-item Python ops.
- Split into `evaluate_factors()` (works for ANY factor model: Two-Tower, ALS,
  popularity) and `evaluate()` (Two-Tower wrapper). Baselines and the neural model now
  share one evaluation code path, so comparisons can't silently diverge.
- Target scores are captured before masking, so a target present in the exclude set can
  never be masked out of its own evaluation (was previously handled with a per-item `if`).
- Fixed `random_baseline_metrics` MRR to truncate at K like the model metrics
  (was computed over all items — inconsistent definitions).

**Baselines (`src/baselines.py`, new)**
- Popularity baseline expressed as a factor model (constant user vector × item counts)
  so it reuses `evaluate_factors` unchanged.
- ALS baseline via the `implicit` library, same embedding dim as the neural model.
- Results saved to `artifacts/baseline_metrics.json`; `make baselines` target added.

**Training (`src/train.py`)**
- Fixed crash when HR@10 never improves (`best_state` stayed `None`; `best_hr` now starts
  at -1 so the first epoch always checkpoints).
- Added final **test-set** evaluation with the best checkpoint (previously only val was
  ever evaluated; the README reported val numbers as "results").
- Saves three serving artifacts: model checkpoint, mappings JSON (now including
  `popular_items` for cold-start fallback and `item_titles`), and a per-user train
  history parquet (for exclude-seen filtering).
- Removed duplicate MLflow artifact logging; removed deprecated
  `ReduceLROnPlateau(verbose=)` arg; params logged as strings (dataclass now has
  non-primitive fields).
- Device selection now prefers **Apple MPS** (Metal GPU) over CPU — big speedup on
  Apple Silicon (`src/utils.py::get_device`).

**Serving (`api/`)**
- `/recommend` now **excludes already-seen items by default** (`exclude_seen: true`),
  using the train-history artifact loaded at startup. This was the most embarrassing
  defect: the API could recommend movies the user had already rated.
- **Cold-start fallback**: unknown users get the top popular items with
  `"strategy": "popularity_fallback"` instead of a 404 (404 only if no popularity list
  exists in the artifacts).
- Responses now include movie **titles**.
- `torch.load(..., weights_only=True)` for safe checkpoint loading.
- Default artifact paths derive mappings/history paths from `MODEL_PATH`, overridable
  via env vars (docker-compose updated).

**Validation (`src/data_validation.py`)**
- Renamed to `validate_interactions`, operates on the canonical `item_id` column
  (no more rename-back-and-forth in train.py).
- Rating range check widened to [0.5, 5] (MovieLens half-star scale).
- Duplicate check is now on (user, item) pairs post-dedup instead of
  (user, item, timestamp) triples on raw data.

**CI / docs**
- `.github/workflows/ci.yml` now triggers on `master` (the actual default branch) as
  well as `main` — CI previously never ran on pushes.
- README rewritten: MovieLens dataset section, honest description of validation
  (pandas checks, with a design-decisions paragraph on why not Great Expectations),
  "uniformly sampled negatives" instead of the incorrect "in-batch negatives" claim,
  cold-start + exclude-seen documented, monitoring removed from the "future work" list
  (it already existed), results table now leads with popularity/ALS baselines.

**Tests** — 36 passing (was 25)
- New `tests/test_evaluate.py`: exact rank/NDCG/MRR values on toy examples, masking
  correctness, target-never-masked property, batching invariance.
- New data tests: k-core guarantees, time-ordering of the split, every mapped user has
  train data, duplicate-pair validation.
- API tests updated: cold-start fallback (200 + strategy), 404 only without fallback,
  exclude-seen on/off behaviour, titles present.

### Verification run (2026-07-06)

- `bash data/download.sh` → 25,000,095 ratings + 62,423 movies converted to parquet.
- `pytest`: **36 passed** (was 25). `ruff check .`: clean.
- `python -m src.baselines` (full dataset — 160,770 users, 19,935 items, 12.1M train):

  | model | HR@10 | NDCG@10 | MRR |
  |-------|-------|---------|-----|
  | random | 0.0005 | 0.0002 | 0.0001 |
  | popularity | 0.0474 | 0.0238 | 0.0167 |
  | ALS | **0.0856** | **0.0426** | **0.0298** |

  Popularity eval: 1.6s for 160K users × 20K items (the vectorised evaluator working).
  ALS train+eval: 43s.
- Smoke train (`--sample-users 10000 --epochs 3`): device=mps, validation PASSED,
  ~13s/epoch on 743K interactions, artifacts saved (model + mappings + history).
- API booted against smoke artifacts and manually exercised:
  - `/health` → 200, correct counts.
  - `/recommend` (known user) → titled recommendations, 24ms steady-state
    (first call ~870ms = MPS warm-up).
  - `/recommend` (unknown user) → `strategy: popularity_fallback`, returns
    Shawshank / Pulp Fiction / Forrest Gump — the canonical MovieLens top-3, which is a
    nice sanity check that popularity is computed correctly.
  - `/similar/318` → titled results. (Similarities are all ≈0.9999 because the smoke
    model is undertrained — expected after 3 epochs on a 6% sample.)

### Left for the user to run / decide

- **Full training run**: `make train` on all 12.1M interactions (~13s/epoch × 16× more
  data ≈ 3–4 min/epoch on MPS; run overnight with default 20 epochs). The README results
  table has a *training* placeholder for the Two-Tower row. The bar to beat: ALS at 0.0856.
- **EDA notebook** (`notebooks/eda.ipynb`) still analyses the old Amazon dataset — redo
  for MovieLens (rating distribution, ratings-per-user/movie, ratings over time).
- **Images** in `images/` are from the Amazon iteration; regenerate training curves and
  experiment comparison after the full MovieLens runs.
- Old Amazon artifacts (`two-tower-v1/v2/v3` results) live in git history only.

---

## 2026-07-20 — Full training run: two real bugs found and fixed before trusting the result

### Context

Ran `make train` (20 epochs, full 12.1M interactions) to fill in the README's `*training*`
placeholder. Before committing to a ~90-minute run, did a scale-check first (50K users,
1 epoch) — clean, so launched the full run. It should not have been trusted on faith:
epoch-by-epoch monitoring caught two real problems that would have produced a misleading
number if left to finish silently.

### Bug 1: `ReduceLROnPlateau` was scheduled on validation HR@10, a noisy metric

HR@10 at this scale is a single leave-one-out hit per user across 160,770 users at a
~1% base rate — epoch-to-epoch swings of 0.005–0.01 are normal statistical noise, not a
plateau signal. `ReduceLROnPlateau(mode="max", patience=2)` was watching exactly this
metric, so two "bad" (noisy, not actually worse) epochs in a row halved the LR — confirmed
in MLflow's `lr` metric history, which showed `0.001 → 0.0005` at step 8. Left running,
the LR would have been crushed to near-zero well before epoch 20.

**Fix**: scheduler now watches train loss (`mode="min"`, `patience=3`) — averaged over
12M+ interactions per epoch, far smoother than a discrete per-user hit/miss metric.

### Bug 2: uniform random negative sampling saturated the BPR loss in one epoch

Even after fixing the scheduler, a 10-epoch diagnostic (50K users) showed loss dropping
sharply in epoch 1 (0.69 → 0.30) then going completely flat for 9 more epochs, with HR@10
never beating its epoch-1 value. Classic signature of BPR with uniform negatives: most
randomly-sampled items are obviously irrelevant to any user, so the model learns to
reject them almost immediately, and further uniform negatives stop carrying gradient —
the loss floor is reached before the model has learned fine-grained ranking among
*plausible* candidates, which is exactly what HR@10 measures.

**Fix**: `RecDataset` now samples negatives proportional to `item_popularity^0.75`
(the word2vec/BPR negative-sampling smoothing exponent) via a pre-built 5M-entry
weighted sampling pool, instead of `random.randint(0, n_items)`. Re-ran the same
10-epoch/50K-user diagnostic: HR@10 rose to a real peak of 0.0423 (vs. the old
sampling's best-ever 0.0149 across the same 10 epochs) before converging — a healthy
rise-then-plateau curve instead of an instant flatline.

### Full run result (both fixes applied)

20-epoch run, early-stopped at epoch 12 (`early_stopping_patience=10` from best epoch 2 —
working as designed, not a failure). ~308s/epoch, one transient 1138s epoch (epoch 4)
traced to macOS swap pressure (16GB machine, Chrome + VS Code + training competing for
memory, swap at 5.17/6GB used) — not a code issue, and it self-resolved next epoch.

Test-set metrics (best checkpoint, epoch 2):

| Model | HR@10 | NDCG@10 | MRR |
|-------|-------|---------|-----|
| Random | 0.0005 | 0.0002 | 0.0001 |
| **Two-Tower (ID-only)** | **0.0375** | **0.0175** | **0.0116** |
| Popularity | 0.0474 | 0.0238 | 0.0167 |
| ALS | 0.0856 | 0.0426 | 0.0298 |

**The Two-Tower loses to both baselines.** This is the honest result, not a bug — the
training curve converges cleanly (rises for 2 epochs, plateaus, early-stops) rather than
trending upward, so more epochs wouldn't close the gap. Booted the API against the real
checkpoint and manually verified end-to-end: `/recommend` for a known user returns
sensible, coherent titled results (a cluster of arthouse/prestige films — Stalker, Lost
Highway, Persona, Broken Flowers — suggesting the embeddings *did* learn real structure,
just not enough to out-rank ALS or popularity), cold-start fallback still returns the
canonical Shawshank/Pulp Fiction/Forrest Gump top-3.

README and `Design Decisions` updated to report this honestly rather than hide it behind
a vague "future work" note — including *why* ALS wins (global least-squares optimum vs.
mini-batch BPR triplets) and what would plausibly close the gap (content features in the
item tower, since that's the one lever ALS structurally can't use).

---

## 2026-07-21 — Learnable temperature: closing the plateau, beating popularity

### Context

The 2026-07-20 entry left the Two-Tower losing to both baselines (HR@10 0.0375 vs.
popularity 0.0474 and ALS 0.0856), converging cleanly after 2 epochs rather than
trending upward. That "converges early, stays flat" shape — not the loss saturation
from the negative-sampling bug, this time the loss *and* HR@10 both plateaued together
after real, healthy-looking training — pointed at a capacity/optimisation limit rather
than another data bug.

### Diagnosis: cosine similarity with no temperature caps the loss's ability to sharpen ranking

Both towers L2-normalise their output (`Tower.forward`, `src/model.py`), so the BPR
loss (`bpr_loss`, fed `pos_scores`/`neg_scores` straight from `model.forward`) only ever
saw a similarity bounded to `[-1, 1]` — in practice a much narrower band near
initialisation. `logsigmoid(pos - neg)` over a narrow, bounded input range has limited
room to push scores apart, which is a well-known failure mode in contrastive/metric
learning (it's exactly why CLIP and SimCLR both learn a temperature/logit-scale rather
than feeding raw cosine similarity into their loss). A bounded logit range is a
plausible, specific explanation for "loss drops fast, then goes dead flat" that doesn't
require another data or scheduling bug.

### Fix: learnable logit-scale, applied only inside the training loss

Added `TwoTowerModel.logit_scale` (an `nn.Parameter`, initialised to `log(10)`) and
`TwoTowerModel.scale()` (`= logit_scale.exp().clamp(max=100)`), following the CLIP
pattern. Critically, **`forward()` is unchanged** — it still returns the raw cosine
score in `[-1, 1]`, so `/similar`, `/recommend`, and the existing
`test_scores_in_range`/`test_embeddings_normalized` tests all keep their original
contract. The scale is applied explicitly in `train.py`'s training loop only:
`loss = bpr_loss(pos_scores * scale, neg_scores * scale)`. This keeps the serving-time
embeddings meaningful as bounded cosine similarities while giving the *loss* a learnable
temperature to work with — the same separation CLIP makes between its embedding space
and its contrastive loss.

### Validation before committing to a full run

Followed the same cheap-diagnostic pattern from the 2026-07-20 entry: 50K users, 10
epochs, before trusting a ~90-minute full run.

| | Old (bugs fixed, no temp scaling) | New (+ temp scaling) |
|---|---|---|
| Best val HR@10 (50K-user diagnostic) | 0.0423 (peaked, then flat) | **0.0740** (still rising at epoch 10) |

The learned `logit_scale` climbed from its init of 10 to **18.3** over 10 epochs and was
still increasing — direct evidence the fixed `[-1, 1]` range had been an active
constraint, not a red herring.

### Full run result

Ran the full 20-epoch, 12.1M-interaction training with the same fix. First attempt was
killed at epoch 5 with no error for reasons that remain unexplained (not a code issue —
MLflow showed a clean, healthy loss curve up to that point); re-launched via `nohup … &
disown` so the process runs fully detached from the tool session instead of depending on
its background-task tracking, and it completed the full 20-epoch budget without
early-stopping (best epoch = 20 — still slowly improving through the whole run, unlike
the old best-epoch-2 collapse). `logit_scale` converged to ~17.1, well above its init of
10.

Test-set metrics (best checkpoint, epoch 20):

| Model | HR@10 | NDCG@10 | MRR |
|-------|-------|---------|-----|
| Random | 0.0005 | 0.0002 | 0.0001 |
| Two-Tower (old, no temp scaling) | 0.0375 | 0.0175 | 0.0116 |
| **Two-Tower (+ temperature scaling)** | **0.0578** | **0.0285** | **0.0197** |
| Popularity | 0.0474 | 0.0238 | 0.0167 |
| ALS | 0.0856 | 0.0426 | 0.0298 |

+54% HR@10 from one architectural fix, and the model now clears the popularity bar for
the first time. Still trails ALS — genre/content features in the item tower (already
planned as the next step) target exactly the remaining gap, since that's the one lever
ALS structurally can't use.

---

## 2026-07-22 — Genre content features: a real but modest gain, honestly reported

### Context

With temperature scaling fixed (previous entry), the Two-Tower beat popularity but still
trailed ALS by ~30%. The planned next lever — the one item ALS structurally can't use —
was content features: `movies.parquet` has genre tags sitting unused since the MovieLens
switch.

### Implementation

Added `build_item_genre_features()` (`src/dataset.py`): a multi-hot matrix over
pipe-separated genre strings, aligned to `item2id`, all-zero rows for items missing
metadata. `Tower` (`src/model.py`) now accepts an optional `feature_dim`, concatenating
content features onto the ID embedding before its MLP. `TwoTowerModel` registers the
genre matrix as a buffer (`item_features`) rather than a parameter — it's fixed data, not
learned, but needs to move with `.to(device)`/`state_dict()` like a parameter would.
Deliberately kept `forward()`'s signature and the buffer indexing internal
(`_item_feat()`) so nothing outside the model needed to change: `train.py` just passes
`item_features=...` to the constructor, `inference.py` reconstructs an empty placeholder
tensor of the right shape from a new `n_item_features` checkpoint field before
`load_state_dict` overwrites it with the real matrix — the genre data ships inside the
`.pt` file, so serving needs no access to `movies.parquet` at all. Added
`Config.use_content_features` as an on/off toggle for clean ablation.

### Diagnostic: promising, but the full run told a different story

Same 50K-user/10-epoch diagnostic pattern as the temperature-scaling change:

| | Temp scaling only | + genre features |
|---|---|---|
| Best val HR@10 (50K-user diagnostic) | 0.0740 | **0.0820** (still rising) |

+11% at reduced scale, still climbing — looked like a clean win. The full 12.1M-
interaction run told a more modest story: early-stopped at epoch 19 (best epoch 9),
test HR@10 = 0.0596 vs. 0.0578 for temperature-scaling alone — **+3%, not +11%**.

### Why the diagnostic overstated the gain

The likely explanation: content features help most where ID embeddings are weakest —
sparse, long-tail items with few interactions. A 50K-user subsample is a sparser dataset
relative to its own catalogue than the full 160K-user run (k-core re-filtering after
subsampling drops the sparsest items and users, but what remains is still proportionally
thinner), so it overweights exactly the regime genre features help in. At full scale,
with 12.1M interactions to train on, the ID embeddings already learn most of what 19
coarse genre categories would add. Lesson: a reduced-scale diagnostic is good for
catching *qualitative* failures (plateaus, saturation, sign errors) fast and cheap, but
its *quantitative* magnitude doesn't necessarily transfer — don't write down the
diagnostic's number as the expected full-scale result, only the direction.

### Final result (both fixes)

Test-set metrics (best checkpoint, epoch 9/19, early-stopped):

| Model | HR@10 | NDCG@10 | MRR |
|-------|-------|---------|-----|
| Random | 0.0005 | 0.0002 | 0.0001 |
| Two-Tower (ID-only, original) | 0.0375 | 0.0175 | 0.0116 |
| Two-Tower (+ temperature scaling) | 0.0578 | 0.0285 | 0.0197 |
| **Two-Tower (+ temperature + genre features)** | **0.0596** | **0.0293** | **0.0203** |
| Popularity | 0.0474 | 0.0238 | 0.0167 |
| ALS | 0.0856 | 0.0426 | 0.0298 |

Two real, stacked improvements (+59% HR@10 total from the original ID-only run), but the
Two-Tower still trails ALS by ~30%. Reporting the modest genre-feature gain honestly
instead of leading with the diagnostic's more flattering number — coarse genre tags are
a weak content signal, and the next lever (richer text/cast features, in-batch
negatives, or sequential modelling — see README's *What I'd Do With More Time*) is a
bigger architectural change, not a quick follow-up.

---

## 2026-08-03 — In-batch negatives: beating ALS, plus portfolio polish

### Context

A portfolio-readiness review identified the strongest remaining move: the model still
trailed ALS (0.0596 vs 0.0856 HR@10), and the one untried lever with a real shot at
closing the gap was **in-batch negatives** — the standard industrial two-tower training
signal, already sitting in the "What I'd Do With More Time" list. Alongside it: stale
Amazon-era images, an EDA notebook analysing the wrong dataset, and no serving latency
numbers. All four were addressed in one session. (The demo/ Gradio app for Hugging Face
Spaces was also built this session — deployment itself deferred to the user's personal
machine because the work-network proxy breaks HF authentication.)

### In-batch sampled softmax: implementation

Replaced per-example sampled BPR negatives with a sampled-softmax loss over in-batch
negatives (`inbatch_softmax_loss`, `src/model.py`): for a batch of B (user, positive)
pairs, compute the B×B score matrix `scale * (U @ V.T)`; the diagonal entries are the
positives, and each row's B−1 off-diagonal entries are its negatives — ~1023 negatives
per positive at batch size 1024, with **zero extra forward passes** (the item embeddings
were already computed as other rows' positives). Two corrections that industrial
implementations consider load-bearing, both included from the start:

- **logQ correction** (Yi et al., 2019): in-batch items appear as negatives proportional
  to their training popularity, so popular items get systematically over-penalised;
  subtracting `log q_j` from each item's logit removes the bias. Computed once from
  train-set item frequencies.
- **Duplicate masking**: at B=1024 over a ~20K-item catalogue, popular items collide in
  a batch constantly. An item appearing as another row's positive is a *false* negative
  for rows with the same item — masked to `-inf` before the cross-entropy.

`RecDataset` gained an `n_negatives=0` mode that skips negative-pool construction
entirely (the 5M-entry pool and per-user positive sets aren't needed), and the BPR path
is preserved behind `Config.use_inbatch_negatives` for clean ablation. 4 new unit tests
(perfect-alignment → near-zero loss, duplicate masking, uniform-logQ invariance,
gradient flow); 46 total passing.

### Diagnostic, then full run

Same gate as every prior change — 50K users / 10 epochs before committing full compute:

| | best val HR@10 (50K diagnostic) |
|---|---|
| + temp + genres (previous best) | 0.0820 |
| + in-batch negatives | **0.1132** (+38%, still rising) |

Full 20-epoch run (~145s/epoch — *faster* than BPR's ~308s despite the B×B matrix,
because the 4-extra-forward-passes-per-positive are gone): best epoch 18, no early stop.

Test-set metrics (best checkpoint):

| Model | HR@10 | NDCG@10 | MRR |
|-------|-------|---------|-----|
| Popularity | 0.0474 | 0.0238 | 0.0167 |
| Two-Tower (+ temp + genres) | 0.0596 | 0.0293 | 0.0203 |
| ALS | 0.0856 | 0.0426 | 0.0298 |
| **Two-Tower (+ in-batch negatives)** | **0.0883** | **0.0435** | **0.0301** |

**The Two-Tower beats ALS on all three metrics** — decisively on HR@10 (+3.2% relative),
narrowly on NDCG@10 and MRR — after three generations of honestly-reported losses. The
API was booted against the new checkpoint and sanity-checked end-to-end: coherent
personalised results (the same test user's recommendations stayed thematically stable
across model generations), cold-start fallback intact.

### Latency benchmark

New `src/benchmark.py` (async httpx, configurable concurrency, real user IDs from the
mappings artifact): p50 **2.7ms** single-client; ~410 req/s saturation at concurrency 16
on one uvicorn worker (queueing-dominated past that). Table added to the README.

### Portfolio polish

- Deleted all 8 stale images (4 Amazon-era EDA plots, 4 old training-curve pngs).
- New `src/plot_style.py` (shared CVD-safe palette + axis chrome), rewritten
  `src/plot_curves.py` (labels each full run by variant, integer epoch ticks), new
  `src/plot_results.py` (HR@10 bar chart, baselines gray / two-tower blue) — all three
  figures now embedded in the README, which previously had *no* images at all.
- `notebooks/eda.ipynb` rewritten for MovieLens 25M with executed outputs: rating
  distribution (implicit threshold visualised), heavy-tail user/movie histograms,
  monthly volume 1995–2019, top-10 sanity check — each finding tied to the pipeline
  decision it motivated.
- README: results narrative rewritten around the win (intermediate losses still in the
  table), new in-batch design-decisions entry, latency section, structure updated.
- `demo/` bundle refreshed with the new checkpoint + updated headline numbers, so the
  Space deploy serves the ALS-beating model.

---

## 2026-10-13 — Watch-history user tower: +60% HR@10; genome features: no measurable gain

### Context

Two inputs had never been tried. The user tower was an ID lookup only, although the
evaluation asks what a user watches *next* — a static embedding weighs a movie watched
years ago the same as one watched yesterday. And `genome-scores.csv` (1,128 tag-relevance
scores per movie) had sat unused in the MovieLens zip while the item tower got only 19
genre flags.

### Implementation

- **Watch history in the user tower** (`--history-len N`, `Config.history_len`): the
  mean item-ID embedding of the user's last N watched movies is concatenated onto the
  user ID embedding before the tower's MLP, reusing the `feature_dim` slot `Tower`
  already had. The embeddings are the item tower's own table, so no new parameters
  beyond a wider first layer.
- **No target leakage**: `build_user_history()` (`src/dataset.py`) lays every user's
  train items out as one flat, time-ordered sequence, registered on the model as buffers.
  `RecDataset` hands each example's row index to the model as its position in that
  sequence, and `_history_feat()` only reads items strictly before it. Eval and serving
  pass no position, so the window ends at the user's last train item. A unit test
  asserts that changing the target or any later item leaves the user embedding unchanged.
- **In-batch path only**: the BPR path scores through `forward()`, which has no notion
  of position, so `history_len` without `--inbatch` raises instead of silently leaking.
- **Genome features** (`--genome`, `Config.use_genome_features`):
  `build_item_genome_features()` pivots the scores into an `(n_items, 1128)` matrix
  plus a coverage flag column, concatenated after the genre features. `download.sh`
  now also converts `genome-scores.csv` to parquet.
- Both are off by default, so earlier results still reproduce. `inference.py` rebuilds
  the history buffers from a new `history_len` checkpoint field; older checkpoints load
  unchanged. 3 new unit tests, 49 total passing.

### Diagnostic (50K users, 10 epochs, in-batch loss)

| Variant | Best val HR@10 | Test HR@10 |
|---|---|---|
| Baseline (ID-only user tower, genres) | 0.1109 | 0.0941 |
| + watch history (20) | **0.1713** | **0.1358** |
| + genome scores | 0.1134 | 0.0987 |
| + history + genome | 0.1716 by epoch 5 (run interrupted at epoch 7) | — |

The baseline reproduced the 0.1132 logged on 2026-08-03 to within noise. Genome scores
covered 12,471 of the 13,616 movies in the sample, yet moved validation HR@10 by
+0.0025 alone and by nothing on top of history — inside the noise at 50K users. Not
taken to a full run. The scores are also computed by GroupLens from the whole dataset,
including the period the held-out interactions come from, so a gain would have needed
that caveat anyway.

### Full run (history only, 20 epochs)

Best epoch 20, validation HR@10 0.1800, ~225–250s/epoch on a GTX 1650 Ti.

| Model | HR@10 | NDCG@10 | MRR |
|-------|-------|---------|-----|
| ALS | 0.0856 | 0.0426 | 0.0298 |
| Two-Tower (+ in-batch negatives) | 0.0883 | 0.0435 | 0.0301 |
| **Two-Tower (+ watch history, 20)** | **0.1409** | **0.0722** | **0.0515** |

+60% HR@10 over the previous best and +65% over ALS. Unlike the genre features, the
diagnostic did not overstate this one: it predicted 0.1358 on test and the full run gave
0.1409. The best epoch was the last, but the final epochs gained about 0.0005 each,
below epoch-to-epoch noise, so the curve had flattened.

### Caveats and what is left

- One run, one seed. The ALS and in-batch rows are the earlier recorded numbers; they
  were not re-run in this session.
- At test time the history stops at the user's last train movie and leaves out the
  validation movie. That matches what ALS sees, and including it would likely help.
- Only a window of 20 was tried, and a mean ignores order within the window.
- The history sequences are saved inside the checkpoint, so it is larger than before.
- The README bar chart and the `demo/` bundle still show the previous model.

---

## 2026-12-22 — Tuned ALS, genre filter for similar movies, resumable training

- ALS was only ever run at default settings. A 12-setting search (`alpha` 1/5/10/20,
  regularization 0.01/0.1/1.0, 64 factors), selected on validation, moved test HR@10 from 0.0856
  to **0.0927**. The two-tower lead is **+52%**, not +65%, and the in-batch-only model (0.0883)
  no longer beats ALS.
- `/similar` filters to items with genre Jaccard >= 0.5. A hand rule, checked by eye only.
- Training saves its state each epoch and resumes after an interruption.
- Fixed `src/baselines.py`, which a cleanup of `build_mappings` had broken.

---

## Issues I Faced (portfolio material)

1. **Python packaging landmine — `pkg_resources` removed.** Fresh Python 3.12 venv +
   `setuptools >= 81` breaks `mlflow 2.12` at import time (`ModuleNotFoundError:
   pkg_resources`). Fix: pin `setuptools<81` in requirements. Lesson: transitive
   dependencies on deprecated stdlib-adjacent packages can break a pinned stack months
   later; pin what your pins depend on.

2. **`pyarrow` version conflict.** mlflow 2.12 requires `pyarrow<16`; installing the
   latest pyarrow broke the resolver. Pinned `pyarrow==15.0.2`. Lesson: when you add a
   new direct dependency that your existing stack also uses transitively, check the
   existing constraint first.

3. **The random baseline was a strawman.** The original project reported "47× better
   than random" — but random is trivially beatable. Under leave-one-out, *popularity*
   is the honest bar, and a Two-Tower over IDs only can genuinely lose to it. Rebuilt the
   results table around popularity and ALS, both running through the exact same
   evaluation code path as the neural model.

4. **Silent serving bug: recommending what you've already watched.** The inference
   function had an `exclude_items` parameter, but the API never passed it — user history
   simply didn't exist at serving time. Fixed by persisting per-user train history as a
   parquet artifact at training time and loading it on API startup. Lesson: an unused
   parameter is a smell — either wire it or delete it.

5. **Untrained embeddings served to production.** ID mappings were built on the full
   dataframe *before* filtering out users with < 3 interactions, so the model allocated
   embedding rows that never received a gradient — and the API happily served them as
   "personalised" recommendations (they were random vectors). Fixed by k-core filtering
   before building mappings, plus a test asserting every mapped user appears in train.

6. **Evaluation was O(users × items) in Python.** The original eval looped user-by-user
   with per-item masking, which would have taken hours on MovieLens-scale data
   (120K+ test users). Vectorised it: batch matmul + rank-by-count
   (`1 + #(scores > target_score)`), which also removed the top-k tie-breaking subtlety.

7. **README/code drift.** The README claimed Great Expectations (never imported) and
   in-batch negatives (actually uniform sampling), and listed already-built monitoring as
   future work. Interviewers read the code — claims that don't match are worse than
   modest claims. Rewrote to match reality and moved the GE decision into an explicit
   design-decisions paragraph.

8. **CI that never ran.** Workflow triggered on pushes to `main`, but the repo's default
   branch is `master` — the green badge was from PR runs only. One-line fix; the lesson
   is to verify automation actually fires, not just that its config exists.

9. **A learning-rate scheduler watching the wrong metric quietly strangled training.**
   `ReduceLROnPlateau` was set to react to validation HR@10 — a metric computed from a
   single leave-one-out hit per user, which swings ±0.005-0.01 between epochs from pure
   sampling noise at this scale. The scheduler read that noise as "no improvement" and
   halved the learning rate twice within 8 epochs (confirmed in MLflow's logged `lr`
   history), which would have crushed it to near-zero well before epoch 20. Lesson: when
   scheduling on a metric, ask whether it's smooth enough to schedule on — train loss
   (averaged over millions of examples) was the better signal than a discrete, high-
   variance evaluation metric that happened to also be the thing I cared about reporting.

10. **Uniform random negative sampling let the BPR loss "solve" the easy 99% and stop
    learning.** Loss dropped sharply in epoch 1, then went completely flat for the rest
    of a 10-epoch diagnostic — HR@10 never beat its epoch-1 value. Root cause: with
    ~20K items, a uniformly random negative is almost always something the user
    obviously wouldn't want, so the model learns to reject the *obvious* case almost
    immediately and gets near-zero gradient from further random negatives — right as
    the harder, more useful signal (ranking *plausible* candidates against each other)
    is what HR@10 actually measures. Switched to popularity-weighted negative sampling
    (`item_count^0.75`, the word2vec smoothing exponent) and the same diagnostic showed
    a real rise-then-converge curve at 3x the old best HR@10. Lesson: a flat loss curve
    after a fast initial drop is a specific, recognisable signature (saturated negative
    sampling) worth knowing on sight, not just "needs more epochs."

11. **Caught both of the above *before* trusting a full ~90-minute run**, using a cheap
    pattern: kill the run at the first sign something's off, reproduce the issue fast at
    reduced scale (10 epochs on a 50K-user subsample, ~12 minutes), fix, and re-validate
    at that same reduced scale before re-committing to full-scale compute. Total cost of
    both diagnostics: ~25 minutes, against what would have been a wasted ~90-minute run
    producing an artificially bad number with no clear explanation. The final trained
    model still lost to the ALS baseline (HR@10 0.0375 vs 0.0856) — but that's now a
    real, explainable result (see the 2026-07-20 entry above) instead of a result
    confounded by two training bugs.

12. **Bounded cosine similarity was quietly capping the loss's ability to sharpen
    rankings.** Even after both bugs above were fixed, the model still converged after
    2 epochs and stayed flat rather than trending upward. Root cause: both towers
    L2-normalise their output, so the BPR loss only ever saw scores in `[-1, 1]` with no
    learnable temperature — a narrow, fixed logit range limits how sharply
    `logsigmoid(pos - neg)` can push a ranking apart, the same problem CLIP/SimCLR solve
    with a learned logit-scale. Added a learnable `TwoTowerModel.scale()` applied only
    inside the training loss (not inside `forward()`, so serving-time cosine scores and
    existing tests were untouched). The scale climbed from its init of 10 to ~17-18 over
    training — direct evidence the fixed range had been an active constraint — and HR@10
    rose 54% (0.0375 → 0.0578), enough to finally clear the popularity baseline. Lesson:
    an early, clean-looking plateau (healthy loss curve, no scheduler/sampling smell)
    can still be a capacity bottleneck rather than "the model has learned all it can" —
    worth checking whether the loss's input range can actually express the ranking
    sharpness the metric demands.

13. **A background training run died with no error and no explanation.** A full-scale
    run tracked as a tool background task was killed mid-training (epoch 5/20) with a
    clean MLflow metric history up to that point and nothing in the log to explain it —
    not a code bug, most likely something in the session/tool lifecycle rather than the
    training process itself. Re-launched via `nohup … & disown` so the process is a
    fully independent OS process, immune to whatever killed the tracked one, and
    monitored it by polling `ps` + querying MLflow directly instead of trusting a single
    tool-level completion signal. Lesson: for long-running jobs (anything past the scale
    of a quick diagnostic), decouple the actual compute from whatever is supervising the
    conversation — a detached process with an external, queryable state (MLflow) survives
    things a conversation-scoped background task doesn't.

14. **A reduced-scale diagnostic caught the right direction but overstated the
    magnitude.** Genre content features showed +11% HR@10 (and still climbing) on a
    50K-user/10-epoch diagnostic, but only +3% on the full 12.1M-interaction run.
    Likely cause: subsampling users and re-applying the k-core filter leaves a dataset
    that's proportionally sparser than the full one, overweighting the long-tail regime
    where content features help most — ID embeddings trained on the full data already
    capture most of what coarse genre tags would add. Reported the honest full-scale
    number rather than the more flattering diagnostic one. Lesson: cheap reduced-scale
    diagnostics are reliable for catching *qualitative* signal (does the loss curve
    plateau? does a metric even move in the right direction?) fast, but their
    *magnitude* doesn't necessarily transfer to full scale — treat the diagnostic as a
    go/no-go gate before committing compute, not as a preview of the final number.


15. **The negative-sampling *distribution* mattered more than the sampling *count*.**
    Going from 4 popularity-weighted sampled negatives to ~1023 in-batch negatives was
    worth +48% HR@10 — more than temperature scaling and genre features combined — and
    it was also *faster* per epoch (145s vs 308s), because in-batch negatives reuse
    embeddings already computed for other rows instead of paying 4 extra forward passes
    per positive. But the naive version would have quietly failed: in-batch items appear
    as negatives proportional to their popularity, so without the logQ correction the
    loss systematically punishes popular items for being popular, and without duplicate
    masking a batch containing the same hit movie twice scores it as its own negative.
    Lesson: the headline technique ("in-batch negatives") is one line of matmul; the
    corrections around it are where the actual engineering lives.

16. **A stale server almost benchmarked the wrong model.** The latency benchmark's
    freshly-booted API logged "startup complete" — then every request 404'd. A `lsof`
    check found a *two-week-old* uvicorn process (from a since-deleted virtualenv, its
    working directory long gone) still holding port 8000 and serving stale routes; the
    new server had logged a bind failure and exited mid-log while the benchmark
    cheerfully hit the zombie. Lesson: before benchmarking (or debugging "impossible"
    API behaviour), verify *which process* owns the port — a healthy-looking response
    proves something is listening, not that it's the thing you just started.

17. **`nohup` output buffering made a healthy run look silent.** The detached full run
    wrote nothing to its log for 9+ minutes (Python buffers stdout when it isn't a tty),
    so the log-tail monitor stayed quiet and the only sign of life was CPU usage.
    MLflow — which the training process writes to synchronously every epoch — was the
    ground truth that showed 3 healthy epochs already logged. Extends lesson #13: an
    external, queryable state store beats log-scraping not just for surviving session
    death, but for observability while the job runs. (`python -u` would also fix the
    log.)

18. **The model wasn't being given what the evaluation asks about.** The chronological
    split scores "what does this user watch next", but for four model generations the
    user tower was a static ID lookup with no notion of recency — every improvement went
    into the loss and the item side. Averaging the last 20 watched movies into the user
    tower was worth +60% HR@10, more than any earlier change. Lesson: before tuning the
    loss, check that the inputs carry the signal the metric rewards.
