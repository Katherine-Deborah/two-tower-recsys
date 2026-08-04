import math

import numpy as np
import torch

from src.evaluate import evaluate_factors, random_baseline_metrics


def test_perfect_model_gets_hr_1():
    """If each user's factor points exactly at their target item, HR@1 = 1."""
    item_factors = torch.eye(5)  # 5 items, one-hot embeddings
    user_factors = torch.eye(5)  # user i loves item i
    test_users = torch.arange(5)
    test_items = torch.arange(5)
    m = evaluate_factors(user_factors, item_factors, test_users, test_items, k=1)
    assert m["HR@1"] == 1.0
    assert m["MRR"] == 1.0


def test_rank_computation_exact():
    """Target scored 3rd-highest -> rank 3 -> NDCG = 1/log2(4), MRR = 1/3."""
    item_factors = torch.tensor([[3.0], [2.0], [1.0], [0.5]])  # fixed item scores
    user_factors = torch.ones(1, 1)
    test_users = torch.tensor([0])
    test_items = torch.tensor([2])  # item 2 has the 3rd-highest score
    m = evaluate_factors(user_factors, item_factors, test_users, test_items, k=10)
    assert abs(m["MRR"] - 1.0 / 3) < 1e-6
    assert abs(m["NDCG@10"] - 1.0 / math.log2(4)) < 1e-6


def test_exclude_train_improves_rank():
    """Masking seen items above the target must improve its rank."""
    item_factors = torch.tensor([[3.0], [2.0], [1.0]])
    user_factors = torch.ones(1, 1)
    test_users = torch.tensor([0])
    test_items = torch.tensor([2])  # worst item, rank 3 unmasked

    unmasked = evaluate_factors(user_factors, item_factors, test_users, test_items, k=1)
    assert unmasked["HR@1"] == 0.0

    exclude = {0: np.array([0, 1])}  # user already saw the two better items
    masked = evaluate_factors(
        user_factors, item_factors, test_users, test_items, k=1, exclude_train=exclude
    )
    assert masked["HR@1"] == 1.0


def test_target_never_masked_by_exclude_set():
    """A target accidentally present in exclude_train must still be rankable."""
    item_factors = torch.tensor([[1.0], [3.0]])
    user_factors = torch.ones(1, 1)
    test_users = torch.tensor([0])
    test_items = torch.tensor([1])
    exclude = {0: np.array([1])}  # exclude set contains the target itself
    m = evaluate_factors(
        user_factors, item_factors, test_users, test_items, k=1, exclude_train=exclude
    )
    assert m["HR@1"] == 1.0


def test_batching_does_not_change_results():
    torch.manual_seed(0)
    user_factors = torch.randn(50, 8)
    item_factors = torch.randn(100, 8)
    test_users = torch.arange(50)
    test_items = torch.randint(0, 100, (50,))
    m_full = evaluate_factors(user_factors, item_factors, test_users, test_items, k=10)
    m_batched = evaluate_factors(
        user_factors, item_factors, test_users, test_items, k=10, batch_size=7
    )
    for key in m_full:
        assert abs(m_full[key] - m_batched[key]) < 1e-6  # float32 accumulation


def test_random_baseline_sane():
    m = random_baseline_metrics(n_items=1000, k=10)
    assert m["HR@10"] == 0.01
    assert 0 < m["MRR"] < m["HR@10"]
