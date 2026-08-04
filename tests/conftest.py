"""
Shared pytest fixtures used across test modules.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from src.model import TwoTowerModel

# ── Shared constants ──────────────────────────────────────────────────────────

N_USERS = 20
N_ITEMS = 40
EMBED_DIM = 8
HIDDEN_DIM = 16


# ── Model fixtures ────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def small_model() -> TwoTowerModel:
    """Tiny TwoTowerModel reused across the test session."""
    torch.manual_seed(0)
    model = TwoTowerModel(N_USERS, N_ITEMS, EMBED_DIM, HIDDEN_DIM)
    model.eval()
    return model


@pytest.fixture(scope="session")
def all_item_embeddings(small_model) -> torch.Tensor:
    return small_model.all_item_embeddings()


# ── Data fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def sample_interactions_df() -> pd.DataFrame:
    """Clean interactions DataFrame (unique user-item pairs) that passes validation."""
    rng = np.random.default_rng(42)
    n_users, n_items, n_rows = 40, 50, 1200
    all_pairs = [(u, i) for u in range(n_users) for i in range(n_items)]
    idx = rng.choice(len(all_pairs), size=n_rows, replace=False)
    return pd.DataFrame({
        "user_id":   [f"U{all_pairs[j][0]:03d}" for j in idx],
        "item_id":   [f"I{all_pairs[j][1]:03d}" for j in idx],
        "rating":    rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], n_rows),
        "timestamp": np.arange(n_rows, dtype=np.int64) * 1000,
    })
