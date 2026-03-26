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
def sample_reviews_df() -> pd.DataFrame:
    """Clean reviews DataFrame that passes all validation checks."""
    rng = np.random.default_rng(42)
    n_users, n_items, n_rows = 10, 20, 1500
    return pd.DataFrame({
        "user_id":     [f"U{i:03d}" for i in rng.integers(0, n_users, n_rows)],
        "parent_asin": [f"I{i:03d}" for i in rng.integers(0, n_items, n_rows)],
        "rating":      rng.uniform(1.0, 5.0, n_rows).round(1),
        "timestamp":   np.arange(n_rows, dtype=np.int64) * 1000,
    })
