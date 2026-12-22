import json
from pathlib import Path

import pandas as pd
import torch

from src.model import TwoTowerModel
from src.utils import get_device


def load_model_and_mappings(
    model_path: str,
    mappings_path: str,
    device: torch.device | None = None,
) -> tuple[TwoTowerModel, dict, torch.Tensor]:
    """
    Load a saved TwoTower model and its mappings bundle.

    Returns (model, mappings, all_item_embeddings) where mappings contains
    user2id, item2id, popular_items, item_titles.
    """
    if device is None:
        device = get_device()

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    n_item_features = checkpoint["n_item_features"]
    item_features = None
    if n_item_features:
        # Placeholder only — load_state_dict below overwrites it with the real
        # genre matrix saved at training time (it's a buffer, not a parameter).
        item_features = torch.zeros(checkpoint["n_items"], n_item_features)

    # Same placeholder trick for the watch-history buffers of a history-based user tower.
    state = checkpoint["model_state_dict"]
    history_len = checkpoint["history_len"]
    history = None
    if history_len:
        history = (torch.zeros_like(state["hist_seq"]), torch.zeros_like(state["hist_start"]))

    model = TwoTowerModel(
        n_users=checkpoint["n_users"],
        n_items=checkpoint["n_items"],
        embed_dim=checkpoint["embed_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        item_features=item_features,
        history=history,
        history_len=history_len,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with open(mappings_path) as f:
        mappings = json.load(f)

    # Pre-compute all item embeddings once — avoids re-running the item tower per request
    all_item_emb = model.all_item_embeddings(device=device)  # (n_items, D)

    return model, mappings, all_item_emb


def load_user_history(history_path: str) -> dict[int, list[int]]:
    """user_idx -> list of train item_idx. Used to exclude already-seen items."""
    if not Path(history_path).exists():
        return {}
    history = pd.read_parquet(history_path)
    return history.groupby("user_idx")["item_idx"].apply(list).to_dict()


def _format_results(
    top_indices: list[int],
    top_scores: list[float],
    id2item: dict[int, str],
    item_titles: dict[str, str] | None = None,
) -> list[dict]:
    results = []
    for rank, (idx, score) in enumerate(zip(top_indices, top_scores), start=1):
        item_id = id2item[idx]
        rec = {"item_id": item_id, "score": round(score, 6), "rank": rank}
        if item_titles:
            rec["title"] = item_titles.get(item_id)
        results.append(rec)
    return results


@torch.no_grad()
def recommend(
    user_id: str,
    model: TwoTowerModel,
    user2id: dict[str, int],
    id2item: dict[int, str],
    all_item_embeddings: torch.Tensor,
    top_k: int = 10,
    exclude_items: list[int] | None = None,
    item_titles: dict[str, str] | None = None,
) -> list[dict]:
    """
    Return top-K recommendations for a user.

    Returns list of {"item_id": str, "score": float, "rank": int, "title": str|None}
    """
    if user_id not in user2id:
        raise KeyError(f"Unknown user_id: {user_id!r}")

    device = all_item_embeddings.device
    uid = torch.tensor([user2id[user_id]], dtype=torch.long, device=device)

    user_emb = model.user_embedding(uid)                          # (1, D)
    scores = (user_emb @ all_item_embeddings.T).squeeze(0)        # (n_items,)

    if exclude_items:
        idx = torch.tensor(exclude_items, dtype=torch.long, device=device)
        scores[idx] = float("-inf")

    top_scores, top_indices = torch.topk(scores, min(top_k, len(scores)))
    return _format_results(top_indices.tolist(), top_scores.tolist(), id2item, item_titles)


@torch.no_grad()
def similar_items(
    item_id: str,
    item2id: dict[str, int],
    id2item: dict[int, str],
    all_item_embeddings: torch.Tensor,
    top_k: int = 10,
    item_titles: dict[str, str] | None = None,
    item_genres: torch.Tensor | None = None,
) -> list[dict]:
    """
    Return top-K items most similar (cosine) to the given item.

    With `item_genres` (multi-hot, n_items x n_genres), only items whose genre
    overlap (Jaccard) with the query is at least 0.5 are kept. This is a
    hand-written filter on top of the model; order is still by cosine.
    """
    if item_id not in item2id:
        raise KeyError(f"Unknown item_id: {item_id!r}")

    iid = item2id[item_id]
    query_emb = all_item_embeddings[iid].unsqueeze(0)             # (1, D)
    # Embeddings are L2-normalised so dot product = cosine similarity
    scores = (query_emb @ all_item_embeddings.T).squeeze(0)       # (n_items,)
    scores[iid] = float("-inf")                                    # exclude self

    if item_genres is not None and item_genres[iid].any():
        shared = (item_genres * item_genres[iid]).sum(dim=1)
        union = item_genres.sum(dim=1) + item_genres[iid].sum() - shared
        scores[shared < 0.5 * union] = float("-inf")

    # May return fewer than top_k if few items pass the filter.
    k = min(top_k, int(torch.isfinite(scores).sum()))
    top_scores, top_indices = torch.topk(scores, k)
    return _format_results(top_indices.tolist(), top_scores.tolist(), id2item, item_titles)
