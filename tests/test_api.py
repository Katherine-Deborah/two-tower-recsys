import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient

from api import dependencies as state
from api.main import app
from src.model import TwoTowerModel

N_USERS, N_ITEMS = 20, 40
EMBED_DIM = 8


@pytest.fixture(autouse=True)
def mock_model_state(monkeypatch):
    """Inject a tiny in-memory model so tests don't need saved artifacts.

    We monkeypatch load_artifacts to a no-op so the lifespan doesn't try to
    read files from disk, then pre-populate the module-level state directly.
    """
    monkeypatch.setattr("api.main.load_artifacts", lambda: None)

    model = TwoTowerModel(N_USERS, N_ITEMS, EMBED_DIM, hidden_dim=16)
    model.eval()

    user2id = {f"U{i:03d}": i for i in range(N_USERS)}
    item2id = {f"I{i:03d}": i for i in range(N_ITEMS)}
    id2item = {v: k for k, v in item2id.items()}
    all_emb = model.all_item_embeddings()

    state.MODEL = model
    state.USER2ID = user2id
    state.ITEM2ID = item2id
    state.ID2ITEM = id2item
    state.ALL_ITEM_EMB = all_emb
    state.MODEL_VERSION = "test-v0"

    yield

    state.MODEL = None
    state.USER2ID = {}
    state.ITEM2ID = {}
    state.ID2ITEM = {}
    state.ALL_ITEM_EMB = None


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ── /health ───────────────────────────────────────────────────────────────────

def test_health_returns_200(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["n_users"] == N_USERS
    assert body["n_items"] == N_ITEMS


# ── /recommend ────────────────────────────────────────────────────────────────

def test_recommend_returns_valid_json(client):
    resp = client.post("/recommend", json={"user_id": "U000", "top_k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_id"] == "U000"
    assert len(body["recommendations"]) == 5
    for rec in body["recommendations"]:
        assert "item_id" in rec
        assert "score" in rec
        assert "rank" in rec


def test_recommend_ranks_are_sequential(client):
    resp = client.post("/recommend", json={"user_id": "U001", "top_k": 10})
    recs = resp.json()["recommendations"]
    ranks = [r["rank"] for r in recs]
    assert ranks == list(range(1, 11))


def test_recommend_unknown_user_returns_404(client):
    resp = client.post("/recommend", json={"user_id": "UNKNOWN_XYZ", "top_k": 5})
    assert resp.status_code == 404


def test_recommend_latency_field_present(client):
    resp = client.post("/recommend", json={"user_id": "U002", "top_k": 3})
    assert "latency_ms" in resp.json()


# ── /similar/{item_id} ────────────────────────────────────────────────────────

def test_similar_returns_valid_json(client):
    resp = client.get("/similar/I000?top_k=5")
    assert resp.status_code == 200
    body = resp.json()
    assert body["item_id"] == "I000"
    assert len(body["similar"]) == 5
    for s in body["similar"]:
        assert s["item_id"] != "I000"  # self excluded


def test_similar_unknown_item_returns_404(client):
    resp = client.get("/similar/NONEXISTENT")
    assert resp.status_code == 404
