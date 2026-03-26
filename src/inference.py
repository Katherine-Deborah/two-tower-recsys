import json
from pathlib import Path

import torch

from src.model import TwoTowerModel


def load_model_and_mappings(
    model_path: str,
    mappings_path: str,
    device: torch.device | None = None,
) -> tuple[TwoTowerModel, dict, dict, torch.Tensor]:
    """
    Load a saved TwoTower model and ID mappings.

    Returns (model, user2id, item2id, all_item_embeddings)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device)
    model = TwoTowerModel(
        n_users=checkpoint["n_users"],
        n_items=checkpoint["n_items"],
        embed_dim=checkpoint["embed_dim"],
        hidden_dim=checkpoint["hidden_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with open(mappings_path) as f:
        mappings = json.load(f)

    user2id: dict[str, int] = mappings["user2id"]
    item2id: dict[str, int] = mappings["item2id"]

    # Pre-compute all item embeddings once — avoids re-running the item tower per request
    all_item_emb = model.all_item_embeddings(device=device)  # (n_items, D)

    return model, user2id, item2id, all_item_emb


@torch.no_grad()
def recommend(
    user_id: str,
    model: TwoTowerModel,
    user2id: dict[str, int],
    id2item: dict[int, str],
    all_item_embeddings: torch.Tensor,
    top_k: int = 10,
    exclude_items: set[int] | None = None,
) -> list[dict]:
    """
    Return top-K recommendations for a user.

    Returns list of {"item_id": str, "score": float, "rank": int}
    """
    if user_id not in user2id:
        raise KeyError(f"Unknown user_id: {user_id!r}")

    device = all_item_embeddings.device
    uid = torch.tensor([user2id[user_id]], dtype=torch.long, device=device)

    user_emb = model.user_embedding(uid)                          # (1, D)
    scores = (user_emb @ all_item_embeddings.T).squeeze(0)        # (n_items,)

    if exclude_items:
        for iid in exclude_items:
            scores[iid] = float("-inf")

    top_scores, top_indices = torch.topk(scores, top_k)
    results = []
    for rank, (idx, score) in enumerate(
        zip(top_indices.tolist(), top_scores.tolist()), start=1
    ):
        results.append({"item_id": id2item[idx], "score": round(score, 6), "rank": rank})

    return results


@torch.no_grad()
def similar_items(
    item_id: str,
    item2id: dict[str, int],
    id2item: dict[int, str],
    all_item_embeddings: torch.Tensor,
    top_k: int = 10,
) -> list[dict]:
    """
    Return top-K items most similar (cosine) to the given item.
    """
    if item_id not in item2id:
        raise KeyError(f"Unknown item_id: {item_id!r}")

    iid = item2id[item_id]
    query_emb = all_item_embeddings[iid].unsqueeze(0)             # (1, D)
    # Embeddings are L2-normalised so dot product = cosine similarity
    scores = (query_emb @ all_item_embeddings.T).squeeze(0)       # (n_items,)
    scores[iid] = float("-inf")                                    # exclude self

    top_scores, top_indices = torch.topk(scores, top_k)
    results = []
    for rank, (idx, score) in enumerate(
        zip(top_indices.tolist(), top_scores.tolist()), start=1
    ):
        results.append({"item_id": id2item[idx], "score": round(score, 6), "rank": rank})

    return results
