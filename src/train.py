import json
import os
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.dataset import (
    RecDataset,
    build_mappings,
    load_and_preprocess,
    split_interactions,
)
from src.evaluate import evaluate
from src.model import TwoTowerModel, bpr_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(cfg: Config | None = None) -> dict:
    if cfg is None:
        cfg = Config()

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    from src.data_validation import print_validation_report, validate_reviews
    import pandas as pd

    print("[train] Loading data...")
    df = load_and_preprocess(cfg)  # deduplicates first
    # Validate the cleaned df (raw file has intentional duplicate timestamps)
    report = validate_reviews(df.rename(columns={"item_id": "parent_asin"}))
    print_validation_report(report)
    if not report["success"]:
        raise ValueError("Data validation failed. Fix issues before training.")
    user2id, item2id, id2user, id2item = build_mappings(df)
    n_users, n_items = len(user2id), len(item2id)
    print(f"[train] {n_users:,} users, {n_items:,} items")

    train_df, val_df, test_df = split_interactions(df, user2id, item2id)
    print(f"[train] train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")

    train_dataset = RecDataset(train_df, n_items, cfg.negative_samples, cfg.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0
    )

    # Build exclude_train for eval (mask positives)
    exclude_train: dict[int, set] = (
        train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    )

    val_users = torch.tensor(val_df["user_idx"].values, dtype=torch.long)
    val_items = torch.tensor(val_df["item_idx"].values, dtype=torch.long)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TwoTowerModel(n_users, n_items, cfg.embedding_dim, cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, verbose=True
    )

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment)

    with mlflow.start_run(run_name=cfg.model_name) as run:
        mlflow.log_params(cfg.__dict__)

        best_hr = 0.0
        best_epoch = 0
        patience_counter = 0
        best_state = None

        # Pre-compute item embeddings once per eval (on device)
        all_item_emb = model.all_item_embeddings(device=device)

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            total_loss = 0.0
            t0 = time.time()

            for user_ids, pos_ids, neg_ids in train_loader:
                user_ids = user_ids.to(device)
                pos_ids = pos_ids.to(device)
                neg_ids = neg_ids.to(device)  # (B, n_neg)

                pos_scores = model(user_ids, pos_ids)

                # Score each negative
                B, N = neg_ids.shape
                neg_ids_flat = neg_ids.view(-1)
                neg_scores = model(
                    user_ids.repeat_interleave(N), neg_ids_flat
                ).view(B, N)

                loss = bpr_loss(pos_scores, neg_scores)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)

            # Eval every epoch
            all_item_emb = model.all_item_embeddings(device=device)
            metrics = evaluate(model, val_users, val_items, all_item_emb, cfg.top_k, exclude_train)

            elapsed = time.time() - t0
            hr_k = metrics[f"HR@{cfg.top_k}"]
            ndcg_k = metrics[f"NDCG@{cfg.top_k}"]
            mrr = metrics["MRR"]

            print(
                f"Epoch {epoch:3d}/{cfg.epochs} | loss={avg_loss:.4f} | "
                f"HR@{cfg.top_k}={hr_k:.4f} | NDCG@{cfg.top_k}={ndcg_k:.4f} | "
                f"MRR={mrr:.4f} | {elapsed:.1f}s"
            )

            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            mlflow.log_metric(f"val_HR_at_{cfg.top_k}", hr_k, step=epoch)
            mlflow.log_metric(f"val_NDCG_at_{cfg.top_k}", ndcg_k, step=epoch)
            mlflow.log_metric("val_MRR", mrr, step=epoch)
            mlflow.log_metric("lr", optimizer.param_groups[0]["lr"], step=epoch)

            scheduler.step(hr_k)

            if hr_k > best_hr:
                best_hr = hr_k
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= cfg.early_stopping_patience:
                    print(f"[train] Early stopping at epoch {epoch} (best epoch={best_epoch})")
                    break

        # ── Save artifacts ────────────────────────────────────────────────────
        Path(cfg.model_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.mappings_dir).mkdir(parents=True, exist_ok=True)

        model_path = f"{cfg.model_dir}/{cfg.model_name}.pt"
        mappings_path = f"{cfg.mappings_dir}/{cfg.model_name}_mappings.json"

        model.load_state_dict(best_state)
        torch.save(
            {
                "model_state_dict": best_state,
                "n_users": n_users,
                "n_items": n_items,
                "embed_dim": cfg.embedding_dim,
                "hidden_dim": cfg.hidden_dim,
            },
            model_path,
        )

        with open(mappings_path, "w") as f:
            json.dump({"user2id": user2id, "item2id": item2id}, f)

        mlflow.log_artifact(model_path)
        mlflow.log_artifact(mappings_path)
        mlflow.log_metric(f"best_val_HR_at_{cfg.top_k}", best_hr)
        mlflow.log_metric("best_epoch", best_epoch)

        # Log the .pt checkpoint as an artifact (avoids pytorch_lightning dep)
        mlflow.log_artifact(model_path, artifact_path="model")

        print(f"\n[train] Best val HR@{cfg.top_k}={best_hr:.4f} at epoch {best_epoch}")

    return {
        "model_path": model_path,
        "mappings_path": mappings_path,
        "best_hr": best_hr,
        "run_id": run.info.run_id,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--neg-samples", type=int, default=4)
    parser.add_argument("--model-name", type=str, default="two-tower-v1")
    args = parser.parse_args()

    cfg = Config(
        embedding_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        epochs=args.epochs,
        negative_samples=args.neg_samples,
        model_name=args.model_name,
    )
    train(cfg)
