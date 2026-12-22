import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.data_validation import print_validation_report, validate_interactions
from src.dataset import (
    RecDataset,
    build_item_genome_features,
    build_item_genre_features,
    build_mappings,
    build_user_history,
    load_and_preprocess,
    split_interactions,
)
from src.evaluate import build_exclude_train, evaluate
from src.model import TwoTowerModel, bpr_loss, inbatch_softmax_loss
from src.utils import get_device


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
    device = get_device()
    print(f"[train] device={device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("[train] Loading data...")
    df = load_and_preprocess(cfg)  # filters + dedupes + k-core BEFORE mappings
    report = validate_interactions(df)
    print_validation_report(report)
    if not report["success"]:
        raise ValueError("Data validation failed. Fix issues before training.")

    user2id, item2id, id2item = build_mappings(df)
    n_users, n_items = len(user2id), len(item2id)
    print(f"[train] {n_users:,} users, {n_items:,} items")

    # Load movies metadata once — reused for content features (below) and for
    # item titles when artifacts are saved.
    movies_df = None
    movies_file = Path(cfg.movies_path)
    if movies_file.exists():
        movies_df = pd.read_parquet(movies_file)

    item_features = None
    if cfg.use_content_features and movies_df is not None:
        item_features = build_item_genre_features(item2id, movies_df)
        print(f"[train] item content features: {item_features.shape[1]} genres")

    if cfg.use_genome_features:
        genome = build_item_genome_features(item2id, pd.read_parquet(cfg.genome_path))
        covered = int(genome[:, -1].sum())
        print(f"[train] genome features: {genome.shape[1] - 1} tags, {covered:,}/{n_items:,} items covered")
        item_features = genome if item_features is None else torch.cat([item_features, genome], dim=1)

    train_df, val_df, test_df = split_interactions(df, user2id, item2id)
    print(f"[train] train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")

    history = None
    if cfg.history_len:
        if not cfg.use_inbatch_negatives:
            # The BPR path scores through model.forward(), which has no notion of
            # an example's position and would feed each target into its own history.
            raise ValueError("history_len requires use_inbatch_negatives (--inbatch)")
        # Row order must match the history sequence: RecDataset hands each row's
        # index to the model as its position in that sequence.
        train_df = train_df.sort_values(["user_idx", "timestamp"], kind="stable")
        history = build_user_history(train_df, n_users)

    n_negatives = 0 if cfg.use_inbatch_negatives else cfg.negative_samples
    train_dataset = RecDataset(train_df, n_items, n_negatives, cfg.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0
    )

    # logQ correction for in-batch sampled softmax: items appear as in-batch
    # negatives proportional to their training frequency, so their logits get
    # log q_j subtracted to undo that sampling bias (Yi et al., 2019).
    log_q = None
    if cfg.use_inbatch_negatives:
        counts = np.bincount(train_df["item_idx"].values, minlength=n_items).astype(np.float64)
        probs = (counts + 1.0) / (counts + 1.0).sum()
        log_q = torch.log(torch.tensor(probs, dtype=torch.float32)).to(device)

    # Known train positives per user — masked during eval
    exclude_train = build_exclude_train(train_df)

    val_users = torch.tensor(val_df["user_idx"].values, dtype=torch.long)
    val_items = torch.tensor(val_df["item_idx"].values, dtype=torch.long)
    test_users = torch.tensor(test_df["user_idx"].values, dtype=torch.long)
    test_items = torch.tensor(test_df["item_idx"].values, dtype=torch.long)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TwoTowerModel(
        n_users, n_items, cfg.embedding_dim, cfg.hidden_dim, item_features=item_features,
        history=history, history_len=cfg.history_len,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Scheduled on train loss, not val HR@K: HR@10 is a single held-out hit
    # per user (~160K noisy Bernoulli draws at a ~1% base rate), so epoch-to-epoch
    # swings of 0.005-0.01 are normal noise, not a plateau signal. Train loss is
    # averaged over 12M+ interactions per epoch and is far smoother.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment)

    with mlflow.start_run(run_name=cfg.model_name) as run:
        mlflow.log_params({k: str(v) for k, v in cfg.__dict__.items()})

        best_hr = -1.0  # accept the first epoch even if HR is 0.0
        best_epoch = 0
        patience_counter = 0
        best_state = None

        # Resume after an interrupted run: state is saved after every epoch.
        resume_path = Path(cfg.model_dir) / f"{cfg.model_name}.resume"
        start_epoch = 1
        if resume_path.exists():
            saved = torch.load(resume_path, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            torch.set_rng_state(saved["rng"])
            best_hr, best_epoch = saved["best_hr"], saved["best_epoch"]
            best_state, patience_counter = saved["best_state"], saved["patience"]
            start_epoch = saved["epoch"] + 1
            print(f"[train] resuming from epoch {start_epoch}")

        for epoch in range(start_epoch, cfg.epochs + 1):
            model.train()
            total_loss = 0.0
            t0 = time.time()

            for batch in train_loader:
                if cfg.use_inbatch_negatives:
                    user_ids, pos_ids, positions = (t.to(device) for t in batch)
                    user_emb = model.user_embedding(user_ids, positions)
                    item_emb = model.item_embedding(pos_ids)
                    loss = inbatch_softmax_loss(
                        user_emb, item_emb, model.scale(), pos_ids, log_q
                    )
                else:
                    user_ids, pos_ids, neg_ids = (t.to(device) for t in batch)

                    pos_scores = model(user_ids, pos_ids)

                    # Score each negative
                    B, N = neg_ids.shape
                    neg_ids_flat = neg_ids.view(-1)
                    neg_scores = model(
                        user_ids.repeat_interleave(N), neg_ids_flat
                    ).view(B, N)

                    scale = model.scale()
                    loss = bpr_loss(pos_scores * scale, neg_scores * scale)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)

            # Eval every epoch
            all_item_emb = model.all_item_embeddings(device=device)
            metrics = evaluate(
                model, val_users, val_items, all_item_emb, cfg.top_k,
                exclude_train, cfg.eval_batch_size,
            )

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
            mlflow.log_metric("logit_scale", model.scale().item(), step=epoch)

            scheduler.step(avg_loss)

            if hr_k > best_hr:
                best_hr = hr_k
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            resume_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = resume_path.with_suffix(".tmp")
            torch.save(
                {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
                    "epoch": epoch, "best_hr": float(best_hr), "best_epoch": best_epoch,
                    "best_state": best_state, "patience": patience_counter,
                },
                tmp_path,
            )
            tmp_path.replace(resume_path)  # never leaves a half-written file

            if patience_counter >= cfg.early_stopping_patience:
                print(f"[train] Early stopping at epoch {epoch} (best epoch={best_epoch})")
                break

        # ── Final test-set evaluation with the best checkpoint ────────────────
        model.load_state_dict(best_state)
        resume_path.unlink(missing_ok=True)
        all_item_emb = model.all_item_embeddings(device=device)
        test_metrics = evaluate(
            model, test_users, test_items, all_item_emb, cfg.top_k,
            exclude_train, cfg.eval_batch_size,
        )
        print(f"[train] Test metrics (best epoch {best_epoch}): {test_metrics}")

        # ── Save artifacts ────────────────────────────────────────────────────
        Path(cfg.model_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.mappings_dir).mkdir(parents=True, exist_ok=True)

        model_path = f"{cfg.model_dir}/{cfg.model_name}.pt"
        mappings_path = f"{cfg.mappings_dir}/{cfg.model_name}_mappings.json"
        history_path = f"{cfg.mappings_dir}/{cfg.model_name}_history.parquet"

        torch.save(
            {
                "model_state_dict": best_state,
                "n_users": n_users,
                "n_items": n_items,
                "embed_dim": cfg.embedding_dim,
                "hidden_dim": cfg.hidden_dim,
                "n_item_features": model.n_item_features,
                "history_len": model.history_len,
            },
            model_path,
        )

        # Popularity order (train counts) — used by the API as cold-start fallback
        pop_counts = train_df["item_idx"].value_counts()
        popular_items = [id2item[i] for i in pop_counts.index[: cfg.n_popular_items]]

        # Item titles (if the movies metadata file exists) — makes API responses readable
        item_titles: dict[str, str] = {}
        if movies_df is not None:
            in_catalogue = movies_df[movies_df["item_id"].isin(item2id)]
            item_titles = dict(zip(in_catalogue["item_id"], in_catalogue["title"]))

        with open(mappings_path, "w") as f:
            json.dump(
                {
                    "user2id": user2id,
                    "item2id": item2id,
                    "popular_items": popular_items,
                    "item_titles": item_titles,
                },
                f,
            )

        # Per-user train history — lets the API exclude already-seen items
        train_df[["user_idx", "item_idx"]].to_parquet(history_path, index=False)

        mlflow.log_artifact(model_path, artifact_path="model")
        mlflow.log_artifact(mappings_path)
        mlflow.log_artifact(history_path)
        mlflow.log_metric(f"best_val_HR_at_{cfg.top_k}", best_hr)
        mlflow.log_metric("best_epoch", best_epoch)
        for name, value in test_metrics.items():
            mlflow.log_metric(f"test_{name.replace('@', '_at_')}", value)

        print(f"\n[train] Best val HR@{cfg.top_k}={best_hr:.4f} at epoch {best_epoch}")

    return {
        "model_path": model_path,
        "mappings_path": mappings_path,
        "history_path": history_path,
        "best_hr": best_hr,
        "test_metrics": test_metrics,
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
    parser.add_argument("--inbatch", action="store_true",
                        help="Train with in-batch sampled-softmax negatives instead of BPR")
    parser.add_argument("--genome", action="store_true",
                        help="Add tag-genome relevance scores to the item tower")
    parser.add_argument("--history-len", type=int, default=0,
                        help="User tower sees the mean of this many recent items (needs --inbatch)")
    parser.add_argument("--min-rating", type=float, default=4.0)
    parser.add_argument("--sample-users", type=int, default=None,
                        help="Subsample this many users for quick experiments")
    parser.add_argument("--model-name", type=str, default="two-tower-v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = Config(
        embedding_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        epochs=args.epochs,
        negative_samples=args.neg_samples,
        use_inbatch_negatives=args.inbatch,
        use_genome_features=args.genome,
        history_len=args.history_len,
        min_rating=args.min_rating,
        sample_users=args.sample_users,
        model_name=args.model_name,
        seed=args.seed,
    )
    train(cfg)
