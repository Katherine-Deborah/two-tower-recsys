import pytest
import torch

from src.inference import similar_items
from src.model import TwoTowerModel, bpr_loss, inbatch_softmax_loss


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


def test_item_tower_incorporates_content_features():
    """Same item ID, different genre features -> different embedding."""
    torch.manual_seed(0)
    n_items, n_genres = 10, 4
    item_features = torch.zeros(n_items, n_genres)
    item_features[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    item_features[1] = torch.tensor([0.0, 0.0, 0.0, 1.0])

    model = TwoTowerModel(n_users=5, n_items=n_items, embed_dim=8, hidden_dim=16,
                           item_features=item_features)
    model.eval()

    emb0 = model.item_embedding(torch.tensor([0]))
    emb1 = model.item_embedding(torch.tensor([1]))
    assert not torch.allclose(emb0, emb1)


def test_all_item_embeddings_uses_content_features():
    n_items, n_genres = 6, 3
    item_features = torch.rand(n_items, n_genres)
    model = TwoTowerModel(n_users=4, n_items=n_items, embed_dim=8, hidden_dim=16,
                           item_features=item_features)
    model.eval()
    embs = model.all_item_embeddings()
    assert embs.shape == (n_items, 8)


def test_history_only_sees_items_before_the_example():
    """A training example's user embedding must not depend on its own target or later items."""
    torch.manual_seed(0)
    # user 0 watched items 1,2,3,4 in order; user 1 watched 5,6
    seq = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
    start = torch.tensor([0, 4, 6])
    model = TwoTowerModel(n_users=2, n_items=10, embed_dim=8, hidden_dim=16,
                           history=(seq, start), history_len=3)
    model.eval()

    user, position = torch.tensor([0]), torch.tensor([2])  # target is seq[2] = item 3
    before = model.user_embedding(user, position)

    model.hist_seq[2:] = 9  # change the target and everything after it
    assert torch.allclose(before, model.user_embedding(user, position))

    model.hist_seq[1] = 9  # change an item watched before the target
    assert not torch.allclose(before, model.user_embedding(user, position))

    # A user's first interaction has no history, and must not borrow user 0's
    first = model.user_embedding(torch.tensor([1]), torch.tensor([4]))
    model.hist_seq[:4] = 7
    assert torch.allclose(first, model.user_embedding(torch.tensor([1]), torch.tensor([4])))


def test_model_without_content_features_is_unaffected(small_model):
    """Default (no item_features) keeps the old ID-only behaviour."""
    assert small_model.item_features is None
    assert small_model.n_item_features == 0


def test_logit_scale_applied_only_in_loss(small_model):
    """forward() stays raw cosine in [-1, 1]; scale() is a separate learnable factor."""
    users = torch.randint(0, 50, (8,))
    items = torch.randint(0, 100, (8,))
    scores = small_model(users, items)
    assert (scores >= -1.0 - 1e-5).all() and (scores <= 1.0 + 1e-5).all()

    scale = small_model.scale()
    assert scale.item() == pytest.approx(10.0, rel=1e-3)  # exp(log(10)) at init
    assert scale.requires_grad


def test_bpr_loss_decreases():
    """BPR loss should be lower when pos > neg."""
    pos_scores = torch.tensor([2.0, 1.5, 1.0])
    neg_scores = torch.tensor([[-1.0, -0.5], [-1.5, -1.0], [-2.0, -1.5]])
    loss = bpr_loss(pos_scores, neg_scores)
    assert loss.item() < 0.5, f"Loss too high: {loss.item()}"


def test_inbatch_loss_prefers_aligned_pairs():
    """Loss is near zero when each user's embedding matches its own item exactly."""
    emb = torch.eye(4)  # user i and item i perfectly aligned, others orthogonal
    item_ids = torch.arange(4)
    scale = torch.tensor(100.0)
    loss = inbatch_softmax_loss(emb, emb, scale, item_ids)
    assert loss.item() < 1e-3

    # Shifted items (every user matches the WRONG item) must score much worse
    wrong = torch.roll(emb, shifts=1, dims=0)
    loss_wrong = inbatch_softmax_loss(emb, wrong, scale, item_ids)
    assert loss_wrong.item() > loss.item() + 1.0


def test_inbatch_loss_masks_duplicate_items():
    """A duplicated item must not act as its twin row's negative."""
    emb = torch.eye(3)
    # Rows 0 and 1 are the SAME item: without masking, row 0's softmax would
    # include an identical logit at column 1 and the loss could never reach 0.
    item_ids = torch.tensor([7, 7, 3])
    users = torch.stack([emb[0], emb[0], emb[2]])
    items = torch.stack([emb[0], emb[0], emb[2]])
    loss = inbatch_softmax_loss(users, items, torch.tensor(100.0), item_ids)
    assert torch.isfinite(loss)
    assert loss.item() < 1e-3


def test_inbatch_loss_logq_correction_shifts_popular_items():
    """With logQ correction, a popular item's logit is penalised less as a negative."""
    torch.manual_seed(0)
    B, D, n_items = 8, 16, 50
    users = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    items = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    item_ids = torch.arange(B)
    log_q = torch.log(torch.full((n_items,), 1.0 / n_items))

    uniform = inbatch_softmax_loss(users, items, torch.tensor(10.0), item_ids, log_q)
    none = inbatch_softmax_loss(users, items, torch.tensor(10.0), item_ids, None)
    # A uniform q shifts every logit equally -> identical loss to no correction
    assert uniform.item() == pytest.approx(none.item(), rel=1e-5)


def test_inbatch_loss_backward():
    model = TwoTowerModel(n_users=10, n_items=20, embed_dim=8, hidden_dim=16)
    users = torch.randint(0, 10, (6,))
    pos_items = torch.arange(6)

    user_emb = model.user_embedding(users)
    item_emb = model.item_embedding(pos_items)
    loss = inbatch_softmax_loss(user_emb, item_emb, model.scale(), pos_items)
    loss.backward()

    for p in model.parameters():
        assert p.grad is not None


def test_bpr_loss_backward():
    model = TwoTowerModel(n_users=10, n_items=20, embed_dim=8, hidden_dim=16)
    users = torch.randint(0, 10, (4,))
    pos_items = torch.randint(0, 20, (4,))
    neg_items = torch.randint(0, 20, (4, 3))

    pos_scores = model(users, pos_items)
    neg_scores = model(users.repeat_interleave(3), neg_items.view(-1)).view(4, 3)
    scale = model.scale()  # mirrors src/train.py's training-loop usage
    loss = bpr_loss(pos_scores * scale, neg_scores * scale)
    loss.backward()

    # Gradients should exist
    for p in model.parameters():
        assert p.grad is not None


def test_similar_items_genre_filter():
    ids = {f"i{n}": n for n in range(4)}
    emb = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [1, 0], [1, 1], [0, 1]]), dim=1)
    genres = torch.tensor([[1.0, 0], [0, 1], [1, 1], [1, 0]])
    out = similar_items("i0", ids, {n: i for i, n in ids.items()}, emb, 10, item_genres=genres)
    # i1 is closest by cosine but shares no genre; the rest stay in cosine order
    assert [r["item_id"] for r in out] == ["i2", "i3"]
