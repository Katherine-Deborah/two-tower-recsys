import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    def __init__(self, n_embeddings: int, embed_dim: int, hidden_dim: int, feature_dim: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(n_embeddings, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim + feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embedding.weight, std=0.01)
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, ids: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embedding(ids)
        if features is not None:
            x = torch.cat([x, features], dim=-1)
        x = self.fc(x)
        return F.normalize(x, dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        item_features: torch.Tensor | None = None,
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embed_dim = embed_dim
        self.n_item_features = item_features.shape[1] if item_features is not None else 0
        self.user_tower = Tower(n_users, embed_dim, hidden_dim)
        self.item_tower = Tower(n_items, embed_dim, hidden_dim, feature_dim=self.n_item_features)
        if item_features is not None:
            # Fixed content features (e.g. multi-hot genres), not learned — registered
            # as a buffer so they travel with .to(device)/state_dict like a parameter
            # would, giving ALS-blind content signal to items the ID embedding alone
            # can't generalise from.
            self.register_buffer("item_features", item_features)
        else:
            self.item_features = None
        # Learnable temperature for the BPR loss only (CLIP/SimCLR-style logit
        # scale). forward() below still returns the raw cosine score in
        # [-1, 1] for serving/eval; scale() is applied explicitly in the
        # training loop so a bounded cosine range doesn't cap how sharp the
        # loss can push the ranking.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)

    def _item_feat(self, item_ids: torch.Tensor) -> torch.Tensor | None:
        if self.item_features is None:
            return None
        return self.item_features[item_ids]

    def forward(
        self, user_ids: torch.Tensor, item_ids: torch.Tensor
    ) -> torch.Tensor:
        """Returns dot-product similarity score for each (user, item) pair."""
        u = self.user_tower(user_ids)
        v = self.item_tower(item_ids, self._item_feat(item_ids))
        return (u * v).sum(dim=-1)

    def user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_ids)

    def item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_ids, self._item_feat(item_ids))

    def all_item_embeddings(self, device: torch.device | None = None) -> torch.Tensor:
        all_ids = torch.arange(self.n_items)
        if device:
            all_ids = all_ids.to(device)
        with torch.no_grad():
            return self.item_tower(all_ids, self._item_feat(all_ids))


def bpr_loss(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
    l2_reg: float = 0.0,
    model_params: list | None = None,
) -> torch.Tensor:
    """
    Bayesian Personalised Ranking loss.
    neg_scores shape: (batch, n_negatives) or (batch,)
    """
    if neg_scores.dim() == 2:
        # Average over negatives
        loss = -F.logsigmoid(pos_scores.unsqueeze(1) - neg_scores).mean()
    else:
        loss = -F.logsigmoid(pos_scores - neg_scores).mean()

    if l2_reg > 0 and model_params:
        l2 = sum(p.norm(2) for p in model_params if p.requires_grad)
        loss = loss + l2_reg * l2

    return loss
