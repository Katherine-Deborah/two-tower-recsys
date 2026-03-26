import math

import torch
import torch.nn.functional as F

from src.model import TwoTowerModel


@torch.no_grad()
def evaluate(
    model: TwoTowerModel,
    test_users: torch.Tensor,
    test_items: torch.Tensor,
    all_item_embeddings: torch.Tensor,
    k: int = 10,
    exclude_train: dict[int, set] | None = None,
) -> dict[str, float]:
    """
    Leave-one-out evaluation.

    For each user, score all items, mask out known positives from train,
    then check if the held-out test item lands in top-K.

    Returns HR@K, NDCG@K, MRR.
    """
    model.eval()
    device = all_item_embeddings.device

    test_users = test_users.to(device)
    test_items = test_items.to(device)

    hits, ndcgs, rrs = [], [], []

    for i in range(len(test_users)):
        user_id = test_users[i].item()
        target_item = test_items[i].item()

        user_emb = model.user_embedding(test_users[i].unsqueeze(0))  # (1, D)
        scores = (user_emb @ all_item_embeddings.T).squeeze(0)       # (n_items,)

        # Mask known train positives to -inf
        if exclude_train and user_id in exclude_train:
            for pos in exclude_train[user_id]:
                if pos != target_item:
                    scores[pos] = float("-inf")

        _, top_k_indices = torch.topk(scores, k)
        top_k = top_k_indices.tolist()

        if target_item in top_k:
            rank = top_k.index(target_item) + 1  # 1-indexed
            hits.append(1.0)
            ndcgs.append(1.0 / math.log2(rank + 1))
            rrs.append(1.0 / rank)
        else:
            hits.append(0.0)
            ndcgs.append(0.0)
            rrs.append(0.0)

    return {
        f"HR@{k}": sum(hits) / len(hits),
        f"NDCG@{k}": sum(ndcgs) / len(ndcgs),
        "MRR": sum(rrs) / len(rrs),
    }


def random_baseline_metrics(n_items: int, k: int = 10) -> dict[str, float]:
    """Theoretical random-recommendation baseline."""
    hr = k / n_items
    # E[NDCG] ≈ E[1/log2(rank+1)] for uniform rank
    ndcg = sum(1.0 / math.log2(r + 2) for r in range(k)) / n_items
    mrr = sum(1.0 / r for r in range(1, n_items + 1)) / n_items
    return {f"HR@{k}": hr, f"NDCG@{k}": ndcg, "MRR": mrr}
