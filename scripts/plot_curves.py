"""
Generate training-curve figures from MLflow runs.

Produces:
  images/training_curves.png      — loss + validation HR@10 for the latest full run
  images/experiment_comparison.png — val HR@10 across all full-scale runs

Usage: python -m scripts.plot_curves
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow

from scripts.plot_style import (
    BASELINE,
    BLUE,
    BLUE_STEPS,
    INK_SECONDARY,
    ORANGE,
    SURFACE,
    new_figure,
    style_axis,
)
from src.config import Config

# Full-scale runs all share the run name "two-tower-v1"; identify each variant
# by its logged test HR@10 (stable — these are the published numbers).
VARIANT_BY_TEST_HR = {
    0.0375: "ID-only",
    0.0578: "+ temperature",
    0.0596: "+ temp + genres",
    0.0883: "+ in-batch negatives",
}


def _full_runs(client, exp_id):
    """Finished full-scale runs (no user subsample, no repeat seeds), oldest first."""
    runs = client.search_runs(
        exp_id, filter_string="status = 'FINISHED'", order_by=["attributes.start_time ASC"]
    )
    return [
        r for r in runs
        if r.data.params.get("sample_users") in (None, "None") and "-seed" not in r.info.run_name
    ]


def _variant_label(run) -> str:
    if run.data.params.get("history_len") not in (None, "0"):
        return "+ watch history"
    hr = round(run.data.metrics.get("test_HR_at_10", -1), 4)
    return VARIANT_BY_TEST_HR.get(hr, run.info.run_name)


def plot_all_runs(out_dir: str = "images") -> None:
    os.makedirs(out_dir, exist_ok=True)

    cfg = Config()
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(cfg.mlflow_experiment)
    if exp is None:
        print("No MLflow experiment found. Run training first.")
        return

    runs = _full_runs(client, exp.experiment_id)
    if not runs:
        print("No finished full-scale runs found.")
        return
    print(f"Found {len(runs)} finished full-scale run(s)")

    # ── Latest run: loss + val HR@10, two panels ─────────────────────────────
    run = runs[-1]
    run_id = run.info.run_id
    k = int(run.data.params.get("top_k", 10))

    loss_h = client.get_metric_history(run_id, "train_loss")
    hr_h = client.get_metric_history(run_id, f"val_HR_at_{k}")
    best_ep = int(run.data.metrics.get("best_epoch", 0))
    best_hr = run.data.metrics.get(f"best_val_HR_at_{k}", 0)

    fig, (ax1, ax2) = new_figure(11, 4, ncols=2)

    ax1.plot([m.step for m in loss_h], [m.value for m in loss_h],
             color=BLUE, linewidth=2, solid_capstyle="round",
             marker="o", markersize=4, markeredgecolor=SURFACE, markeredgewidth=1)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss")
    ax1.set_title("Training loss", fontweight="bold", fontsize=11)
    style_axis(ax1, integer_x=True)

    ax2.plot([m.step for m in hr_h], [m.value for m in hr_h],
             color=BLUE, linewidth=2, solid_capstyle="round",
             marker="o", markersize=4, markeredgecolor=SURFACE, markeredgewidth=1)
    ax2.axvline(best_ep, color=BASELINE, linewidth=1)
    ax2.annotate(f"best epoch {best_ep}\nHR@{k}={best_hr:.4f}",
                 xy=(best_ep, best_hr), xytext=(6, -18), textcoords="offset points",
                 fontsize=8.5, color=INK_SECONDARY)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(f"Validation HR@{k}")
    ax2.set_title(f"Validation HR@{k}", fontweight="bold", fontsize=11)
    style_axis(ax2, integer_x=True)

    label = _variant_label(run)
    fig.suptitle(f"Two-Tower ({label}) — full MovieLens 25M run",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fname = f"{out_dir}/training_curves.png"
    plt.savefig(fname, bbox_inches="tight", dpi=150, facecolor=SURFACE)
    plt.close()
    print(f"Saved {fname}")

    # ── All full runs: val HR@10 comparison ──────────────────────────────────
    fig, ax = new_figure(9, 4.5)
    n = len(runs)
    for i, r in enumerate(runs):
        hr_h = client.get_metric_history(r.info.run_id, "val_HR_at_10")
        if not hr_h:
            continue
        # Oldest variants take the lightest ordinal-safe blue steps; the most
        # recent run gets the strongest ink and the accent slot.
        color = BLUE_STEPS[min(i + max(0, 4 - n), 3)] if i < n - 1 else ORANGE
        ax.plot([m.step for m in hr_h], [m.value for m in hr_h],
                color=color, linewidth=2, solid_capstyle="round",
                marker="o", markersize=4, markeredgecolor=SURFACE, markeredgewidth=1,
                label=_variant_label(r))

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation HR@10")
    ax.set_title("Validation HR@10 across full-scale runs", fontweight="bold", fontsize=12)
    style_axis(ax, integer_x=True)
    leg = ax.legend(fontsize=9, frameon=False)
    for text in leg.get_texts():
        text.set_color(INK_SECONDARY)

    plt.tight_layout()
    fname = f"{out_dir}/experiment_comparison.png"
    plt.savefig(fname, bbox_inches="tight", dpi=150, facecolor=SURFACE)
    plt.close()
    print(f"Saved {fname}")


if __name__ == "__main__":
    plot_all_runs()
