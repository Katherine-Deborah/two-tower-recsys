
import pytest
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
    state.ITEM_TITLES = {f"I{i:03d}": f"Movie {i}" for i in range(N_ITEMS)}
    state.POPULAR_ITEMS = [f"I{i:03d}" for i in range(N_ITEMS)]
    state.USER_HISTORY = {0: [0, 1, 2]}  # U000 has seen items I000-I002

    yield

    state.MODEL = None
    state.USER2ID = {}
    state.ITEM2ID = {}
    state.ID2ITEM = {}
    state.ALL_ITEM_EMB = None
    state.ITEM_TITLES = {}
    state.POPULAR_ITEMS = []
    state.USER_HISTORY = {}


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


def test_recommend_unknown_user_gets_popularity_fallback(client):
    resp = client.post("/recommend", json={"user_id": "UNKNOWN_XYZ", "top_k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["strategy"] == "popularity_fallback"
    assert len(body["recommendations"]) == 5
    # Fallback recommends the most popular items in order
    assert body["recommendations"][0]["item_id"] == "I000"


def test_recommend_unknown_user_404_without_fallback(client):
    state.POPULAR_ITEMS = []
    resp = client.post("/recommend", json={"user_id": "UNKNOWN_XYZ", "top_k": 5})
    assert resp.status_code == 404


def test_recommend_excludes_seen_items(client):
    # U000's history is items I000-I002; with only 40 items and top_k=40
    # impossible, use top_k=37 (40 - 3 seen) and assert none of the seen appear
    resp = client.post("/recommend", json={"user_id": "U000", "top_k": 37})
    assert resp.status_code == 200
    rec_ids = {r["item_id"] for r in resp.json()["recommendations"]}
    assert rec_ids.isdisjoint({"I000", "I001", "I002"})


def test_recommend_can_include_seen_when_disabled(client):
    resp = client.post(
        "/recommend", json={"user_id": "U000", "top_k": 40, "exclude_seen": False}
    )
    rec_ids = {r["item_id"] for r in resp.json()["recommendations"]}
    assert {"I000", "I001", "I002"} <= rec_ids  # all items returned, seen included


def test_recommend_includes_titles(client):
    resp = client.post("/recommend", json={"user_id": "U002", "top_k": 3})
    for rec in resp.json()["recommendations"]:
        assert rec["title"] is not None


def test_recommend_latency_field_present(client):
    resp = client.post("/recommend", json={"user_id": "U002", "top_k": 3})
    assert "latency_ms" in resp.json()
    assert resp.json()["strategy"] == "model"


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
