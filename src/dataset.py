import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import Config


def load_and_preprocess(cfg: Config) -> pd.DataFrame:
    df = pd.read_parquet(cfg.data_path)
    # Use parent_asin as item identifier (groups product variants)
    df = df[["user_id", "parent_asin", "rating", "timestamp"]].dropna()
    df = df.rename(columns={"parent_asin": "item_id"})
    df["timestamp"] = df["timestamp"].astype(np.int64)

    # Deduplicate: keep the most recent review per (user, item)
    df = df.sort_values("timestamp").drop_duplicates(subset=["user_id", "item_id"], keep="last")
    return df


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
    """
    df = df.sort_values("timestamp")
    df["user_idx"] = df["user_id"].map(user2id)
    df["item_idx"] = df["item_id"].map(item2id)

    # Only keep users with >= 3 interactions so train/val/test are all non-empty
    counts = df.groupby("user_id")["item_id"].count()
    valid_users = counts[counts >= 3].index
    df = df[df["user_id"].isin(valid_users)]

    df["rank"] = df.groupby("user_id").cumcount(ascending=False)  # 0 = most recent
    test_df = df[df["rank"] == 0].copy()
    val_df = df[df["rank"] == 1].copy()
    train_df = df[df["rank"] >= 2].copy()

    return train_df, val_df, test_df


class RecDataset(Dataset):
    """
    Returns (user_idx, pos_item_idx, neg_item_idxs) for BPR training.
    """

    def __init__(
        self,
        interactions: pd.DataFrame,
        n_items: int,
        n_negatives: int = 4,
        seed: int = 42,
    ):
        self.users = torch.tensor(interactions["user_idx"].values, dtype=torch.long)
        self.items = torch.tensor(interactions["item_idx"].values, dtype=torch.long)
        self.n_items = n_items
        self.n_negatives = n_negatives

        # Pre-build positive item set per user for negative sampling
        self.user_positives: dict[int, set] = (
            interactions.groupby("user_idx")["item_idx"].apply(set).to_dict()
        )
        random.seed(seed)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user = self.users[idx].item()
        pos = self.items[idx].item()
        positives = self.user_positives.get(user, set())

        negs = []
        while len(negs) < self.n_negatives:
            neg = random.randint(0, self.n_items - 1)
            if neg not in positives:
                negs.append(neg)

        return (
            torch.tensor(user, dtype=torch.long),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(negs, dtype=torch.long),
        )
