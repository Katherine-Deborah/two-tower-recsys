"""
Non-neural baselines evaluated under the exact same chronological evaluation protocol
as the Two-Tower model. If the neural model can't beat popularity, it isn't
learning personalisation — this is the honest bar, not the random baseline.

Usage:
    python -m src.baselines [--sample-users N] [--min-rating R]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from src.config import Config
from src.dataset import build_mappings, load_and_preprocess, split_interactions
from src.evaluate import build_exclude_train, evaluate_factors, random_baseline_metrics


def popularity_baseline(
    train_df, n_users: int, n_items: int, test_users, test_items, k, exclude_train
) -> dict[str, float]:
    """
    Rank items by train interaction count for every user.
    Implemented as a factor model: constant user factor x item popularity,
    so it reuses the exact evaluation code path of the neural model.
    """
    counts = np.zeros(n_items, dtype=np.float32)
    vc = train_df["item_idx"].value_counts()
    counts[vc.index.values] = vc.values

    user_factors = torch.ones(n_users, 1)
    item_factors = torch.from_numpy(counts).unsqueeze(1)  # (n_items, 1)
    return evaluate_factors(
        user_factors, item_factors, test_users, test_items, k, exclude_train
    )


def als_factors(
    train_df, n_users: int, n_items: int, factors: int = 64, regularization: float = 0.01,
    alpha: float = 1.0, iterations: int = 15, seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Implicit-feedback ALS (Hu, Koren & Volinsky 2008) via the `implicit` library."""
    from implicit.als import AlternatingLeastSquares

    user_items = csr_matrix(
        (
            np.ones(len(train_df), dtype=np.float32),
            (train_df["user_idx"].values, train_df["item_idx"].values),
        ),
        shape=(n_users, n_items),
    )

    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        alpha=alpha,
        iterations=iterations,
        random_state=seed,
    )
    model.fit(user_items, show_progress=False)

    user_factors = torch.from_numpy(np.asarray(model.user_factors))
    item_factors = torch.from_numpy(np.asarray(model.item_factors))
    return user_factors, item_factors


def run_baselines(cfg: Config | None = None) -> dict[str, dict[str, float]]:
    if cfg is None:
        cfg = Config()

    print("[baselines] Loading data...")
    df = load_and_preprocess(cfg)
    user2id, item2id, _ = build_mappings(df)
    n_users, n_items = len(user2id), len(item2id)
    train_df, val_df, test_df = split_interactions(df, user2id, item2id)
    print(f"[baselines] {n_users:,} users, {n_items:,} items, train={len(train_df):,}")

    exclude_train = build_exclude_train(train_df)
    test_users = torch.tensor(test_df["user_idx"].values, dtype=torch.long)
    test_items = torch.tensor(test_df["item_idx"].values, dtype=torch.long)
    k = cfg.top_k

    results: dict[str, dict[str, float]] = {}

    results["random"] = random_baseline_metrics(n_items, k)

    t0 = time.time()
    results["popularity"] = popularity_baseline(
        train_df, n_users, n_items, test_users, test_items, k, exclude_train
    )
    print(f"[baselines] popularity done in {time.time() - t0:.1f}s")

    # Tune ALS on the validation item, then score only the winner on test.
    val_users = torch.tensor(val_df["user_idx"].values, dtype=torch.long)
    val_items = torch.tensor(val_df["item_idx"].values, dtype=torch.long)
    trials, best, best_factors = [], None, None
    for alpha in (1, 5, 10, 20):
        for reg in (0.01, 0.1, 1.0):
            t0 = time.time()
            factors = als_factors(
                train_df, n_users, n_items, cfg.embedding_dim, reg, alpha, seed=cfg.seed
            )
            val = evaluate_factors(*factors, val_users, val_items, k, exclude_train)
            trial = {"alpha": alpha, "regularization": reg, f"val_HR@{k}": val[f"HR@{k}"]}
            trials.append(trial)
            print(f"[baselines] ALS {trial} ({time.time() - t0:.0f}s)", flush=True)
            if best is None or trial[f"val_HR@{k}"] > best[f"val_HR@{k}"]:
                best, best_factors = trial, factors
    results["als"] = evaluate_factors(*best_factors, test_users, test_items, k, exclude_train)
    print(f"[baselines] best ALS: {best}")
    Path("artifacts").mkdir(exist_ok=True)
    with open("artifacts/als_tuning.json", "w") as f:
        json.dump({"best": best, "trials": trials}, f, indent=2)

    print(f"\n{'model':<12} {'HR@' + str(k):>8} {'NDCG@' + str(k):>8} {'MRR':>8}")
    for name, m in results.items():
        print(f"{name:<12} {m[f'HR@{k}']:>8.4f} {m[f'NDCG@{k}']:>8.4f} {m['MRR']:>8.4f}")

    out = Path("artifacts") / "baseline_metrics.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[baselines] Saved -> {out}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-users", type=int, default=None)
    parser.add_argument("--min-rating", type=float, default=4.0)
    args = parser.parse_args()

    run_baselines(Config(sample_users=args.sample_users, min_rating=args.min_rating))
