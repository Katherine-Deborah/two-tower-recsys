import numpy as np
import pandas as pd

from src.data_validation import validate_interactions
from src.dataset import (
    RecDataset,
    build_item_genome_features,
    build_item_genre_features,
    build_mappings,
    build_user_history,
    kcore_filter,
    split_interactions,
)


def _make_df(n_users=40, n_items=50, n_rows=1200, seed=0):
    """Unique (user, item) pairs so the dedup validation check passes."""
    rng = np.random.default_rng(seed)
    all_pairs = [(u, i) for u in range(n_users) for i in range(n_items)]
    idx = rng.choice(len(all_pairs), size=n_rows, replace=False)
    users = [f"U{all_pairs[j][0]:03d}" for j in idx]
    items = [f"I{all_pairs[j][1]:03d}" for j in idx]
    return pd.DataFrame(
        {
            "user_id": users,
            "item_id": items,
            "rating": rng.choice([0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0], n_rows),
            "timestamp": np.arange(n_rows, dtype=np.int64) * 1000,
        }
    )


# ── Validation ────────────────────────────────────────────────────────────────

def test_validation_passes_on_clean_data():
    df = _make_df()
    report = validate_interactions(df)
    assert report["success"], report["results"]


def test_validation_fails_on_null_user():
    df = _make_df()
    df.loc[0, "user_id"] = None
    report = validate_interactions(df)
    assert not report["success"]
    failed = [r["name"] for r in report["results"] if not r["passed"]]
    assert "no_null_user_id" in failed


def test_validation_fails_on_bad_rating():
    df = _make_df()
    df.loc[0, "rating"] = 6.0
    report = validate_interactions(df)
    assert not report["success"]


def test_validation_fails_on_duplicate_pairs():
    df = _make_df()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    report = validate_interactions(df)
    assert not report["success"]
    failed = [r["name"] for r in report["results"] if not r["passed"]]
    assert "no_duplicate_user_item_pairs" in failed


# ── k-core filter ─────────────────────────────────────────────────────────────

def test_kcore_filter_enforces_minimums():
    df = _make_df(n_users=30, n_items=40, n_rows=600)
    filtered = kcore_filter(df, k=5)
    assert (filtered.groupby("user_id")["item_id"].count() >= 5).all()
    assert (filtered.groupby("item_id")["user_id"].count() >= 5).all()


def test_kcore_filter_floor_of_three():
    """Even with k=1, every user keeps >= 3 interactions (the chronological split needs it)."""
    df = _make_df(n_users=30, n_items=40, n_rows=600)
    filtered = kcore_filter(df, k=1)
    assert (filtered.groupby("user_id")["item_id"].count() >= 3).all()


# ── Dataset ───────────────────────────────────────────────────────────────────

def _build_dataset(n_users=15, n_items=30, n_rows=250):
    df = _make_df(n_users, n_items, n_rows)
    df = kcore_filter(df, k=3)  # mirror the real pipeline: filter BEFORE mappings
    user2id, item2id, _ = build_mappings(df)
    train_df, val_df, test_df = split_interactions(df, user2id, item2id)
    return train_df, val_df, test_df, user2id, item2id


def test_dataset_non_empty():
    train_df, val_df, test_df, user2id, item2id = _build_dataset()
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0


def test_every_mapped_user_appears_in_train():
    """Every user the model allocates an embedding for must have train data."""
    train_df, val_df, test_df, user2id, item2id = _build_dataset()
    assert set(user2id.values()) == set(train_df["user_idx"].unique())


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

    train_pairs = set(zip(train_df["user_idx"], train_df["item_idx"]))
    test_pairs = set(zip(test_df["user_idx"], test_df["item_idx"]))
    overlap = train_pairs & test_pairs
    assert len(overlap) == 0, f"{len(overlap)} test pairs leaked into train"


def test_split_is_time_ordered():
    """The test interaction must be the most recent one for every user."""
    train_df, val_df, test_df, user2id, item2id = _build_dataset()
    max_train_ts = train_df.groupby("user_idx")["timestamp"].max()
    test_ts = test_df.set_index("user_idx")["timestamp"]
    val_ts = val_df.set_index("user_idx")["timestamp"]
    common = max_train_ts.index.intersection(test_ts.index)
    assert (test_ts.loc[common] > max_train_ts.loc[common]).all()
    assert (test_ts.loc[common] > val_ts.loc[common]).all()


# ── Content features ──────────────────────────────────────────────────────────

def test_genre_features_shape_and_multihot():
    item2id = {"I1": 0, "I2": 1, "I3": 2}
    movies = pd.DataFrame({
        "item_id": ["I1", "I2", "I3"],
        "title": ["A", "B", "C"],
        "genres": ["Action|Comedy", "Comedy", "(no genres listed)"],
    })
    features = build_item_genre_features(item2id, movies)
    assert features.shape == (3, 2)  # 2 distinct genres: Action, Comedy

    # I1 has both genres -> row sums to 2; I2 has one -> sums to 1; I3 -> all zero
    row_sums = features.sum(dim=1).tolist()
    assert sorted(row_sums) == [0.0, 1.0, 2.0]


def test_genre_features_missing_movie_gets_zero_row():
    item2id = {"I1": 0, "I_UNKNOWN": 1}
    movies = pd.DataFrame({
        "item_id": ["I1"],
        "title": ["A"],
        "genres": ["Drama"],
    })
    features = build_item_genre_features(item2id, movies)
    assert features.shape == (2, 1)
    assert features[1].sum().item() == 0.0  # I_UNKNOWN has no metadata


def test_genome_features_flag_uncovered_items():
    item2id = {"I1": 0, "I_UNKNOWN": 1, "I2": 2}
    genome = pd.DataFrame({
        "item_id": ["I1", "I1", "I2", "I2", "I_NOT_IN_CATALOGUE", "I_NOT_IN_CATALOGUE"],
        "tag_id": [1, 2, 1, 2, 1, 2],
        "relevance": [0.125, 0.75, 0.5, 0.25, 1.0, 1.0],
    })
    features = build_item_genome_features(item2id, genome)
    assert features.tolist() == [
        [0.125, 0.75, 1.0],
        [0.0, 0.0, 0.0],  # no genome data: zero scores, coverage flag off
        [0.5, 0.25, 1.0],
    ]


def test_user_history_layout():
    train_df, _, _, user2id, _ = _build_dataset()
    train_df = train_df.sort_values(["user_idx", "timestamp"], kind="stable")
    seq, start = build_user_history(train_df, len(user2id))
    for u, group in train_df.groupby("user_idx"):
        assert seq[start[u] : start[u + 1]].tolist() == group["item_idx"].tolist()


def test_negative_sampling_avoids_positives():
    train_df, _, _, user2id, item2id = _build_dataset()
    n_items = len(item2id)
    ds = RecDataset(train_df, n_items, n_negatives=5, seed=42)

    for i in range(min(50, len(ds))):
        user, pos, negs = ds[i]
        user_id = user.item()
        neg_ids = negs.tolist()
        positives = ds.user_positives.get(user_id, set())
        for neg in neg_ids:
            assert neg not in positives, f"Negative {neg} is a known positive for user {user_id}"
