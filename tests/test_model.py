import pytest
import torch
import torch.nn.functional as F

from src.model import TwoTowerModel, bpr_loss


@pytest.fixture
def small_model():
    return TwoTowerModel(n_users=50, n_items=100, embed_dim=16, hidden_dim=32)


def test_forward_shape(small_model):
    users = torch.randint(0, 50, (8,))
    items = torch.randint(0, 100, (8,))
    scores = small_model(users, items)
    assert scores.shape == (8,), f"Expected (8,), got {scores.shape}"


def test_embeddings_normalized(small_model):
    users = torch.arange(10)
    items = torch.arange(10)
    u_emb = small_model.user_embedding(users)
    i_emb = small_model.item_embedding(items)
    u_norms = u_emb.norm(dim=-1)
    i_norms = i_emb.norm(dim=-1)
    assert torch.allclose(u_norms, torch.ones(10), atol=1e-5), "User embeddings not unit norm"
    assert torch.allclose(i_norms, torch.ones(10), atol=1e-5), "Item embeddings not unit norm"


def test_scores_in_range(small_model):
    """Dot product of unit vectors must be in [-1, 1]."""
    users = torch.randint(0, 50, (32,))
    items = torch.randint(0, 100, (32,))
    scores = small_model(users, items)
    assert (scores >= -1.0 - 1e-5).all()
    assert (scores <= 1.0 + 1e-5).all()


def test_all_item_embeddings_shape(small_model):
    embs = small_model.all_item_embeddings()
    assert embs.shape == (100, 16)


def test_save_load(small_model, tmp_path):
    path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": small_model.state_dict(),
            "n_users": small_model.n_users,
            "n_items": small_model.n_items,
            "embed_dim": small_model.embed_dim,
            "hidden_dim": 32,
        },
        path,
    )
    loaded = TwoTowerModel(n_users=50, n_items=100, embed_dim=16, hidden_dim=32)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    loaded.load_state_dict(ck["model_state_dict"])

    users = torch.randint(0, 50, (4,))
    items = torch.randint(0, 100, (4,))
    assert torch.allclose(small_model(users, items), loaded(users, items))


def test_bpr_loss_decreases():
    """BPR loss should be lower when pos > neg."""
    pos_scores = torch.tensor([2.0, 1.5, 1.0])
    neg_scores = torch.tensor([[-1.0, -0.5], [-1.5, -1.0], [-2.0, -1.5]])
    loss = bpr_loss(pos_scores, neg_scores)
    assert loss.item() < 0.5, f"Loss too high: {loss.item()}"


def test_bpr_loss_backward():
    model = TwoTowerModel(n_users=10, n_items=20, embed_dim=8, hidden_dim=16)
    users = torch.randint(0, 10, (4,))
    pos_items = torch.randint(0, 20, (4,))
    neg_items = torch.randint(0, 20, (4, 3))

    pos_scores = model(users, pos_items)
    neg_scores = model(users.repeat_interleave(3), neg_items.view(-1)).view(4, 3)
    loss = bpr_loss(pos_scores, neg_scores)
    loss.backward()

    # Gradients should exist
    for p in model.parameters():
        assert p.grad is not None
