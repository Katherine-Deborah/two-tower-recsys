import math

import numpy as np
import torch

from src.model import TwoTowerModel


@torch.no_grad()
def evaluate_factors(
    user_factors: torch.Tensor,
    item_factors: torch.Tensor,
    test_users: torch.Tensor,
    test_items: torch.Tensor,
    k: int = 10,
    exclude_train: dict[int, np.ndarray] | None = None,
    batch_size: int = 2048,
) -> dict[str, float]:
    """
    Vectorised chronological-split evaluation for any factor model.

    Scores every test user against every item in one matmul per batch,
    masks each user's known train positives, then computes the rank of the
    held-out item as 1 + (number of items scored above it). No top-k sort,
    no per-user Python loop over items.

    Works for the Two-Tower model, ALS factors, or a popularity baseline
    (constant user factor x item popularity).

    Returns HR@K, NDCG@K, MRR (all truncated at K).
    """
    device = item_factors.device
    n = len(test_users)
    hits = ndcgs = rrs = 0.0

    for start in range(0, n, batch_size):
        users = test_users[start : start + batch_size].to(device)
        targets = test_items[start : start + batch_size].to(device)

        scores = user_factors[users] @ item_factors.T  # (B, n_items)
        # Target score BEFORE masking, so a target accidentally present in the
        # exclude set can never be masked out of its own evaluation.
        target_scores = scores.gather(1, targets.unsqueeze(1))  # (B, 1)

        if exclude_train:
            rows, cols = [], []
            for i, uid in enumerate(users.tolist()):
                seen = exclude_train.get(uid)
                if seen is not None and len(seen):
                    rows.append(np.full(len(seen), i))
                    cols.append(seen)
            if rows:
                row_idx = torch.from_numpy(np.concatenate(rows)).to(device)
                col_idx = torch.from_numpy(np.concatenate(cols)).to(device)
                scores[row_idx, col_idx] = float("-inf")

        ranks = (scores > target_scores).sum(dim=1) + 1  # (B,), 1-indexed
        in_top_k = ranks <= k
        r = ranks[in_top_k].float()

        hits += in_top_k.sum().item()
        ndcgs += (1.0 / torch.log2(r + 1)).sum().item()
        rrs += (1.0 / r).sum().item()

    return {
        f"HR@{k}": hits / n,
        f"NDCG@{k}": ndcgs / n,
        "MRR": rrs / n,
    }


@torch.no_grad()
def evaluate(
    model: TwoTowerModel,
    test_users: torch.Tensor,
    test_items: torch.Tensor,
    all_item_embeddings: torch.Tensor,
    k: int = 10,
    exclude_train: dict[int, np.ndarray] | None = None,
    batch_size: int = 2048,
) -> dict[str, float]:
    """Chronological-split evaluation of a TwoTowerModel against the full catalogue."""
    model.eval()
    device = all_item_embeddings.device

    # Encode all users once (cheap: n_users x embed_dim), then rank in batches
    all_users = torch.arange(model.n_users, device=device)
    user_factors = torch.cat(
        [
            model.user_embedding(all_users[i : i + 8192])
            for i in range(0, model.n_users, 8192)
        ]
    )

    return evaluate_factors(
        user_factors,
        all_item_embeddings,
        test_users,
        test_items,
        k=k,
        exclude_train=exclude_train,
        batch_size=batch_size,
    )


def build_exclude_train(train_df) -> dict[int, np.ndarray]:
    """user_idx -> array of train item_idx, for masking known positives in eval."""
    return {
        u: g.values for u, g in train_df.groupby("user_idx")["item_idx"]
    }


def random_baseline_metrics(n_items: int, k: int = 10) -> dict[str, float]:
    """Theoretical random-recommendation baseline."""
    hr = k / n_items
    # E[NDCG] approx E[1/log2(rank+1)] for uniform rank
    ndcg = sum(1.0 / math.log2(r + 2) for r in range(k)) / n_items
    mrr = sum(1.0 / r for r in range(1, k + 1)) / n_items
    return {f"HR@{k}": hr, f"NDCG@{k}": ndcg, "MRR": mrr}
