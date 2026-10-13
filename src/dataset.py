import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import Config


def load_and_preprocess(cfg: Config) -> pd.DataFrame:
    """
    Load MovieLens ratings and produce an implicit-feedback interaction log.

    Steps:
      1. Keep ratings >= cfg.min_rating as positive interactions
      2. Deduplicate (user, item), keeping the most recent
      3. Iterative k-core filter: every user AND item has >= cfg.min_interactions
      4. Optional user subsample for quick experiments
    """
    df = pd.read_parquet(cfg.data_path)
    df = df[["user_id", "item_id", "rating", "timestamp"]].dropna()
    df["timestamp"] = df["timestamp"].astype(np.int64)

    df = df[df["rating"] >= cfg.min_rating]

    # Deduplicate: keep the most recent interaction per (user, item)
    df = df.sort_values("timestamp").drop_duplicates(subset=["user_id", "item_id"], keep="last")

    df = kcore_filter(df, cfg.min_interactions)

    if cfg.sample_users:
        rng = np.random.default_rng(cfg.seed)
        users = df["user_id"].unique()
        if cfg.sample_users < len(users):
            keep = rng.choice(users, size=cfg.sample_users, replace=False)
            df = df[df["user_id"].isin(set(keep))]
            # Re-apply k-core: sampling can drop items below the threshold
            df = kcore_filter(df, cfg.min_interactions)

    return df


def kcore_filter(df: pd.DataFrame, k: int, max_iters: int = 20) -> pd.DataFrame:
    """
    Iteratively drop users and items with fewer than k interactions until stable.
    Guarantees every remaining user has >= k interactions, so the leave-one-out
    split (train/val/test per user) is always non-empty.
    """
    k = max(k, 3)  # leave-one-out needs >= 3 interactions per user
    for _ in range(max_iters):
        n_before = len(df)
        user_counts = df.groupby("user_id")["item_id"].transform("count")
        df = df[user_counts >= k]
        item_counts = df.groupby("item_id")["user_id"].transform("count")
        df = df[item_counts >= k]
        if len(df) == n_before:
            break
    return df


def build_item_genre_features(item2id: dict[str, int], movies: pd.DataFrame) -> torch.Tensor:
    """
    Multi-hot genre feature matrix aligned with item2id, shape (n_items, n_genres).

    Items missing from `movies` (or with no listed genres) get an all-zero row —
    the ID embedding still represents them on its own; this only adds a content
    signal where genre data is available, so ALS (which has no content channel at
    all) is the one baseline this can't converge towards by construction.
    """
    movies = movies.drop_duplicates(subset="item_id", keep="first")
    genre_lists = {
        row.item_id: [g for g in row.genres.split("|") if g and g != "(no genres listed)"]
        for row in movies.itertuples()
    }

    all_genres = sorted({g for genres in genre_lists.values() for g in genres})
    genre2idx = {g: i for i, g in enumerate(all_genres)}

    n_items = len(item2id)
    n_genres = len(all_genres)
    features = np.zeros((n_items, n_genres), dtype=np.float32)

    for item_id, idx in item2id.items():
        for g in genre_lists.get(item_id, []):
            features[idx, genre2idx[g]] = 1.0

    return torch.from_numpy(features)


def build_item_genome_features(item2id: dict[str, int], genome: pd.DataFrame) -> torch.Tensor:
    """
    Tag-genome relevance matrix aligned with item2id, shape (n_items, n_tags + 1).

    `genome` is the long-form genome-scores table (item_id, tag_id, relevance).
    The genome only covers part of the catalogue, so the last column flags
    whether the item has genome data at all — uncovered items get an all-zero
    row, which the flag lets the tower tell apart from "every tag irrelevant".
    """
    wide = genome.pivot(index="item_id", columns="tag_id", values="relevance")
    items = sorted(item2id, key=item2id.get)
    covered = wide.index.intersection(items)

    features = np.zeros((len(items), wide.shape[1] + 1), dtype=np.float32)
    rows = [item2id[i] for i in covered]
    features[rows, :-1] = wide.loc[covered].to_numpy(dtype=np.float32)
    features[rows, -1] = 1.0

    return torch.from_numpy(features)


def build_user_history(train_df: pd.DataFrame, n_users: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Flat per-user watch sequences for the history-based user tower.

    Returns (seq, start): `seq` is every train item_idx ordered by user then
    time, and user u's sequence is seq[start[u]:start[u + 1]]. `train_df` must
    already be sorted by (user_idx, timestamp), so that row i of the frame is
    position i of `seq` — the training loop relies on that to give each example
    only the items watched before it.
    """
    assert train_df["user_idx"].is_monotonic_increasing, "sort train_df by (user_idx, timestamp)"
    seq = torch.from_numpy(train_df["item_idx"].to_numpy(dtype=np.int32))
    counts = np.bincount(train_df["user_idx"].to_numpy(), minlength=n_users)
    start = torch.from_numpy(np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
    return seq, start


def build_mappings(df: pd.DataFrame) -> tuple[dict, dict, dict, dict]:
    users = sorted(df["user_id"].unique())
    items = sorted(df["item_id"].unique())
    user2id = {u: i for i, u in enumerate(users)}
    item2id = {it: i for i, it in enumerate(items)}
    id2user = {i: u for u, i in user2id.items()}
    id2item = {i: it for it, i in item2id.items()}
    return user2id, item2id, id2user, id2item


def split_interactions(
    df: pd.DataFrame, user2id: dict, item2id: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Leave-one-out split (time-based):
      - test  = last interaction per user
      - val   = second-to-last interaction per user
      - train = everything else

    Assumes the k-core filter already guaranteed >= 3 interactions per user,
    so mappings contain no users that vanish from train (every embedding
    the model allocates actually gets gradient updates).
    """
    df = df.sort_values("timestamp")
    df["user_idx"] = df["user_id"].map(user2id)
    df["item_idx"] = df["item_id"].map(item2id)

    df["rank"] = df.groupby("user_id").cumcount(ascending=False)  # 0 = most recent
    test_df = df[df["rank"] == 0].copy()
    val_df = df[df["rank"] == 1].copy()
    train_df = df[df["rank"] >= 2].copy()

    return train_df, val_df, test_df


class RecDataset(Dataset):
    """
    Returns (user_idx, pos_item_idx, neg_item_idxs) for BPR training, or
    (user_idx, pos_item_idx, row) when n_negatives=0 (in-batch negatives mode,
    where the other positives in each batch serve as negatives and no sampling
    is needed at all). `row` is the example's row in `interactions`, which the
    history-based user tower uses to look up what the user watched before it.

    When sampling, negatives are drawn proportional to item popularity^0.75
    (the word2vec/BPR negative-sampling smoothing exponent), not uniformly.
    Uniform random negatives are almost always long-tail items the model can
    separate from any positive almost immediately, so the BPR loss saturates
    within one epoch and stops producing useful gradient. Popularity-weighted
    sampling keeps serving "hard" negatives (plausible, popular items the user
    didn't interact with), which is what actually drives top-K ranking quality.
    """

    def __init__(
        self,
        interactions: pd.DataFrame,
        n_items: int,
        n_negatives: int = 4,
        seed: int = 42,
        neg_pool_size: int = 5_000_000,
    ):
        self.users = torch.tensor(interactions["user_idx"].values, dtype=torch.long)
        self.items = torch.tensor(interactions["item_idx"].values, dtype=torch.long)
        self.n_items = n_items
        self.n_negatives = n_negatives

        if n_negatives == 0:
            return  # in-batch mode: no sampling pool or per-user positive sets needed

        # Pre-build positive item set per user for negative sampling
        self.user_positives: dict[int, set] = (
            interactions.groupby("user_idx")["item_idx"].apply(set).to_dict()
        )

        item_counts = np.bincount(interactions["item_idx"].values, minlength=n_items).astype(np.float64)
        weights = (item_counts + 1.0) ** 0.75
        probs = weights / weights.sum()
        rng = np.random.default_rng(seed)
        self.neg_pool = rng.choice(n_items, size=neg_pool_size, p=probs).astype(np.int64)

        random.seed(seed)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int):
        if self.n_negatives == 0:
            return self.users[idx], self.items[idx], idx

        user = self.users[idx].item()
        pos = self.items[idx].item()
        positives = self.user_positives.get(user, set())

        negs = []
        while len(negs) < self.n_negatives:
            neg = int(self.neg_pool[random.randint(0, len(self.neg_pool) - 1)])
            if neg not in positives:
                negs.append(neg)

        return (
            torch.tensor(user, dtype=torch.long),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(negs, dtype=torch.long),
        )
