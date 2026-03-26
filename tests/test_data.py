import numpy as np
import pandas as pd
import pytest
import torch

from src.data_validation import validate_reviews
from src.dataset import RecDataset, build_mappings, split_interactions


def _make_df(n_users=10, n_items=20, n_rows=1500, seed=0):
    rng = np.random.default_rng(seed)
    users = [f"U{i:03d}" for i in range(n_users)]
    items = [f"I{i:03d}" for i in range(n_items)]
    return pd.DataFrame(
        {
            "user_id": rng.choice(users, n_rows),
            "parent_asin": rng.choice(items, n_rows),
            "rating": rng.uniform(1.0, 5.0, n_rows).round(1),
            "timestamp": np.arange(n_rows, dtype=np.int64) * 1000,
        }
    )


# ── Validation ────────────────────────────────────────────────────────────────

def test_validation_passes_on_clean_data():
    df = _make_df()
    report = validate_reviews(df)
    assert report["success"], report["results"]


def test_validation_fails_on_null_user():
    df = _make_df()
    df.loc[0, "user_id"] = None
    report = validate_reviews(df)
    assert not report["success"]
    failed = [r["name"] for r in report["results"] if not r["passed"]]
    assert "no_null_user_id" in failed


def test_validation_fails_on_bad_rating():
    df = _make_df()
    df.loc[0, "rating"] = 6.0
    report = validate_reviews(df)
    assert not report["success"]


# ── Dataset ───────────────────────────────────────────────────────────────────

def _build_dataset(n_users=15, n_items=30, n_rows=200):
    df_raw = _make_df(n_users, n_items, n_rows)
    # Rename to match load_and_preprocess output
    df = df_raw.rename(columns={"parent_asin": "item_id"})
    df = df.sort_values("timestamp").drop_duplicates(subset=["user_id", "item_id"], keep="last")
    user2id, item2id, _, _ = build_mappings(df)
    train_df, val_df, test_df = split_interactions(df, user2id, item2id)
    return train_df, val_df, test_df, user2id, item2id


def test_dataset_non_empty():
    train_df, val_df, test_df, user2id, item2id = _build_dataset()
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0


def test_dataset_batch_shape():
    train_df, _, _, user2id, item2id = _build_dataset()
    n_items = len(item2id)
    ds = RecDataset(train_df, n_items, n_negatives=3)
    user, pos, negs = ds[0]
    assert user.shape == ()
    assert pos.shape == ()
    assert negs.shape == (3,)


def test_no_id_leak_between_splits():
    """No test item should appear in a position that leaks ground truth."""
    train_df, val_df, test_df, user2id, item2id = _build_dataset()

    # Same user can appear in all splits (different interactions), but
    # test rank==0 rows must not also appear as rank==0 in train
    train_pairs = set(zip(train_df["user_idx"], train_df["item_idx"]))
    test_pairs = set(zip(test_df["user_idx"], test_df["item_idx"]))
    # The test item (last interaction) should NOT be in train
    overlap = train_pairs & test_pairs
    assert len(overlap) == 0, f"{len(overlap)} test pairs leaked into train"


def test_negative_sampling_avoids_positives():
    train_df, _, _, user2id, item2id = _build_dataset()
    n_items = len(item2id)
    ds = RecDataset(train_df, n_items, n_negatives=5, seed=42)

    for i in range(min(50, len(ds))):
        user, pos, negs = ds[i]
        user_id = user.item()
        pos_id = pos.item()
        neg_ids = negs.tolist()
        positives = ds.user_positives.get(user_id, set())
        for neg in neg_ids:
            assert neg not in positives, f"Negative {neg} is a known positive for user {user_id}"
