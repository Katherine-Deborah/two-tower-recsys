import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    def __init__(self, n_embeddings: int, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(n_embeddings, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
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

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        x = self.fc(x)
        return F.normalize(x, dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, n_users: int, n_items: int, embed_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embed_dim = embed_dim
        self.user_tower = Tower(n_users, embed_dim, hidden_dim)
        self.item_tower = Tower(n_items, embed_dim, hidden_dim)

    def forward(
        self, user_ids: torch.Tensor, item_ids: torch.Tensor
    ) -> torch.Tensor:
        """Returns dot-product similarity score for each (user, item) pair."""
        u = self.user_tower(user_ids)
        v = self.item_tower(item_ids)
        return (u * v).sum(dim=-1)

    def user_embedding(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_ids)

    def item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_ids)

    def all_item_embeddings(self, device: torch.device | None = None) -> torch.Tensor:
        all_ids = torch.arange(self.n_items)
        if device:
            all_ids = all_ids.to(device)
        with torch.no_grad():
            return self.item_tower(all_ids)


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
