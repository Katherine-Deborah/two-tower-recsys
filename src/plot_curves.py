"""
Generate training curve plots from MLflow runs.
Usage: python -m src.plot_curves
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import mlflow

from src.config import Config


def plot_all_runs(out_dir: str = "images") -> None:
    os.makedirs(out_dir, exist_ok=True)

    cfg = Config()
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(cfg.mlflow_experiment)
    if exp is None:
        print("No MLflow experiment found. Run training first.")
        return

    runs = client.search_runs(
        exp.experiment_id,
        filter_string="status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
    )
    if not runs:
        print("No finished runs found.")
        return

    print(f"Found {len(runs)} finished run(s)")

    # ── Per-run individual curves ─────────────────────────────────────────────
    for run in runs:
        name = run.info.run_name
        run_id = run.info.run_id
        k = int(run.data.params.get("top_k", 10))

        loss_h  = client.get_metric_history(run_id, "train_loss")
        hr_h    = client.get_metric_history(run_id, f"val_HR_at_{k}")
        ndcg_h  = client.get_metric_history(run_id, f"val_NDCG_at_{k}")

        if not loss_h:
            continue

        epochs    = [m.step for m in loss_h]
        losses    = [m.value for m in loss_h]
        hr_vals   = [m.value for m in hr_h]
        ndcg_vals = [m.value for m in ndcg_h]

        embed_dim = run.data.params.get("embedding_dim", "?")
        lr        = run.data.params.get("lr", "?")
        best_hr   = run.data.metrics.get(f"best_val_HR_at_{k}", 0)
        best_ep   = int(run.data.metrics.get("best_epoch", 0))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

        ax1.plot(epochs, losses, color="#3b82f6", linewidth=2, marker="o", markersize=3)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("BPR Loss")
        ax1.set_title("Training Loss", fontweight="bold")

        ax2.plot(epochs, hr_vals,   color="#10b981", linewidth=2,
                 marker="o", markersize=3, label=f"HR@{k}")
        ax2.plot(epochs, ndcg_vals, color="#8b5cf6", linewidth=2,
                 marker="s", markersize=3, label=f"NDCG@{k}")
        ax2.axvline(best_ep, color="#ef4444", linewidth=1, linestyle="--", alpha=0.6,
                    label=f"Best epoch {best_ep}")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Metric")
        ax2.set_title("Validation Metrics", fontweight="bold")
        ax2.legend(fontsize=9)

        fig.suptitle(
            f"{name}  (embed={embed_dim}, lr={lr})  —  best HR@{k}={best_hr:.4f}",
            fontsize=11, fontweight="bold"
        )
        plt.tight_layout()

        fname = f"{out_dir}/training_curves_{name}.png"
        plt.savefig(fname, bbox_inches="tight")
        plt.close()
        print(f"Saved {fname}")

    # ── Combined HR@K comparison across all runs ──────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#3b82f6", "#f59e0b", "#10b981", "#8b5cf6", "#ef4444"]

    for i, run in enumerate(runs):
        name  = run.info.run_name
        run_id = run.info.run_id
        k     = int(run.data.params.get("top_k", 10))
        hr_h  = client.get_metric_history(run_id, f"val_HR_at_{k}")
        if not hr_h:
            continue
        epochs  = [m.step for m in hr_h]
        hr_vals = [m.value for m in hr_h]
        embed   = run.data.params.get("embedding_dim", "?")
        lr      = run.data.params.get("lr", "?")
        ax.plot(epochs, hr_vals, color=colors[i % len(colors)], linewidth=2,
                marker="o", markersize=3, label=f"{name} (d={embed}, lr={lr})")

    ax.axhline(0.0004, color="#6b7280", linewidth=1, linestyle=":", label="Random baseline")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel(f"HR@10", fontsize=11)
    ax.set_title("Experiment Comparison — Validation HR@10", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)

    plt.tight_layout()
    fname = f"{out_dir}/experiment_comparison.png"
    plt.savefig(fname, bbox_inches="tight")
    plt.close()
    print(f"Saved {fname}")


if __name__ == "__main__":
    plot_all_runs()
