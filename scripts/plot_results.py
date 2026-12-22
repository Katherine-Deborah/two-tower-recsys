"""
Generate the README results bar chart: test HR@10 for every model.

Baselines come from artifacts/baseline_metrics.json; Two-Tower variants from
the finished full-scale MLflow runs (same variant mapping as plot_curves).

Usage: python -m scripts.plot_results
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow

from scripts.plot_curves import _full_runs, _variant_label
from scripts.plot_style import (
    BLUE_STEPS,
    INK,
    INK_SECONDARY,
    SURFACE,
    new_figure,
    style_axis,
)
from src.config import Config

BASELINE_GRAY = "#898781"


def plot_results(out_dir: str = "images") -> None:
    os.makedirs(out_dir, exist_ok=True)
    cfg = Config()

    with open("artifacts/baseline_metrics.json") as f:
        baselines = json.load(f)

    rows = [
        ("Random", baselines["random"]["HR@10"], BASELINE_GRAY),
        ("Popularity", baselines["popularity"]["HR@10"], BASELINE_GRAY),
        ("ALS (tuned)", baselines["als"]["HR@10"], BASELINE_GRAY),
    ]

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(cfg.mlflow_experiment)
    tt_runs = _full_runs(client, exp.experiment_id) if exp else []
    for i, run in enumerate(tt_runs):
        hr = run.data.metrics.get("test_HR_at_10")
        if hr is None:
            continue
        step = BLUE_STEPS[min(i + max(0, 4 - len(tt_runs)), 3)]
        rows.append((f"Two-Tower ({_variant_label(run)})", hr, step))

    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colors = [r[2] for r in rows]

    fig, ax = new_figure(9, 0.55 * len(rows) + 1.2)
    bars = ax.barh(labels, values, color=colors, height=0.55)

    for bar, value in zip(bars, values):
        ax.text(value + max(values) * 0.012, bar.get_y() + bar.get_height() / 2,
                f"{value:.4f}", va="center", fontsize=9, color=INK_SECONDARY)

    ax.set_xlabel("Test HR@10 (chronological split, full catalogue)")
    ax.set_xlim(0, max(values) * 1.14)
    ax.set_title("MovieLens 25M — test HR@10 by model", fontweight="bold",
                 fontsize=12, loc="left", color=INK)
    style_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=10, labelcolor=INK)

    handles = [plt.Rectangle((0, 0), 1, 1, color=BASELINE_GRAY),
               plt.Rectangle((0, 0), 1, 1, color=BLUE_STEPS[-2])]
    leg = ax.legend(handles, ["Baseline", "Two-Tower (this work)"],
                    fontsize=9, frameon=False, loc="lower right")
    for text in leg.get_texts():
        text.set_color(INK_SECONDARY)

    plt.tight_layout()
    fname = f"{out_dir}/results_hr10.png"
    plt.savefig(fname, bbox_inches="tight", dpi=150, facecolor=SURFACE)
    plt.close()
    print(f"Saved {fname}")


if __name__ == "__main__":
    plot_results()
