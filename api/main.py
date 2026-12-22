import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from api import dependencies as state
from api.dependencies import load_artifacts
from api.schemas import (
    HealthResponse,
    Item,
    RecommendRequest,
    RecommendResponse,
    SimilarResponse,
)
from src.inference import recommend, similar_items

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Custom Prometheus metrics ──────────────────────────────────────────────────
RECOMMENDATIONS_TOTAL = Counter(
    "recsys_recommendations_total",
    "Total number of recommendation requests served",
    ["model_version"],
)
UNKNOWN_USERS_TOTAL = Counter(
    "recsys_unknown_users_total",
    "Requests for user IDs not in the model",
)
INFERENCE_LATENCY = Histogram(
    "recsys_inference_latency_seconds",
    "Time spent computing recommendations (model forward pass only)",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
SIMILAR_LATENCY = Histogram(
    "recsys_similar_latency_seconds",
    "Time spent computing similar-item lookups",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="RecSys API",
    description="Real-time recommendation API backed by a Two-Tower embedding model.",
    version="0.1.0",
    lifespan=lifespan,
)

# Auto-instruments: http_requests_total, http_request_duration_seconds,
# http_requests_in_progress — all labelled by method + endpoint + status.
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_version=state.MODEL_VERSION,
        n_users=len(state.USER2ID),
        n_items=len(state.ITEM2ID),
        timestamp=datetime.now(timezone.utc),
    )


@app.post("/recommend", response_model=RecommendResponse)
def post_recommendations(req: RecommendRequest):
    """Get top-K recommendations for a user (POST with JSON body)."""
    return _recommend(req.user_id, req.top_k, req.exclude_seen)


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def get_recommendations(user_id: str, top_k: int = 10, exclude_seen: bool = True):
    """Get top-K recommendations for a user (REST-style GET)."""
    return _recommend(user_id, top_k, exclude_seen)


def _popularity_fallback(user_id: str, top_k: int, t0: float) -> RecommendResponse:
    """Cold-start: recommend globally popular items to users the model doesn't know."""
    n = len(state.POPULAR_ITEMS)
    recs = [
        Item(
            item_id=item_id,
            score=round(1.0 - rank / max(n, 1), 6),  # monotone popularity proxy
            rank=rank + 1,
            title=state.ITEM_TITLES.get(item_id),
        )
        for rank, item_id in enumerate(state.POPULAR_ITEMS[:top_k])
    ]
    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info("recommend user=%s cold-start fallback latency_ms=%.1f", user_id, latency_ms)
    return RecommendResponse(
        user_id=user_id,
        recommendations=recs,
        model_version=state.MODEL_VERSION,
        latency_ms=round(latency_ms, 2),
        strategy="popularity_fallback",
    )


def _recommend(user_id: str, top_k: int, exclude_seen: bool = True) -> RecommendResponse:
    if state.MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    t0 = time.perf_counter()

    if user_id not in state.USER2ID:
        UNKNOWN_USERS_TOTAL.inc()
        if state.POPULAR_ITEMS:
            return _popularity_fallback(user_id, top_k, t0)
        raise HTTPException(status_code=404, detail=f"Unknown user_id: {user_id!r}")

    exclude_items = state.USER_HISTORY.get(state.USER2ID[user_id]) if exclude_seen else None
    recs = recommend(
        user_id,
        state.MODEL,
        state.USER2ID,
        state.ID2ITEM,
        state.ALL_ITEM_EMB,
        top_k,
        exclude_items=exclude_items,
        item_titles=state.ITEM_TITLES,
    )
    latency_s = time.perf_counter() - t0

    INFERENCE_LATENCY.observe(latency_s)
    RECOMMENDATIONS_TOTAL.labels(model_version=state.MODEL_VERSION).inc()

    latency_ms = latency_s * 1000
    logger.info("recommend user=%s top_k=%d latency_ms=%.1f", user_id, top_k, latency_ms)

    return RecommendResponse(
        user_id=user_id,
        recommendations=[Item(**r) for r in recs],
        model_version=state.MODEL_VERSION,
        latency_ms=round(latency_ms, 2),
    )


@app.get("/similar/{item_id}", response_model=SimilarResponse)
def get_similar(item_id: str, top_k: int = 10):
    """Find items with the most similar embedding to the given item."""
    if state.MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if item_id not in state.ITEM2ID:
        raise HTTPException(status_code=404, detail=f"Unknown item_id: {item_id!r}")

    t0 = time.perf_counter()
    sim = similar_items(
        item_id,
        state.ITEM2ID,
        state.ID2ITEM,
        state.ALL_ITEM_EMB,
        top_k,
        item_titles=state.ITEM_TITLES,
        item_genres=state.MODEL.item_features,
    )
    latency_s = time.perf_counter() - t0

    SIMILAR_LATENCY.observe(latency_s)
    logger.info("similar item=%s top_k=%d latency_ms=%.1f", item_id, top_k, latency_s * 1000)

    return SimilarResponse(
        item_id=item_id,
        similar=[Item(**r) for r in sim],
        model_version=state.MODEL_VERSION,
        latency_ms=round(latency_s * 1000, 2),
    )
