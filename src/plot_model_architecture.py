"""
Generates a clean draw.io-style model architecture diagram.
Run: python -m src.plot_model_architecture
"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ── Colour palette ────────────────────────────────────────────────────────────
C_HEADER   = "#1565C0"   # dark blue  – tower headers
C_EMBED    = "#1976D2"   # blue       – embedding
C_LAYER    = "#0288D1"   # mid-blue   – linear layers
C_NORM     = "#00838F"   # teal       – L2 normalise
C_DOT      = "#E53935"   # red        – dot product
C_LOSS     = "#6A1B9A"   # purple     – BPR loss
C_INFER    = "#2E7D32"   # green      – inference box
C_INPUT    = "#455A64"   # slate      – input IDs
C_ARROW    = "#546E7A"   # slate arrow
WHITE      = "#FFFFFF"
LIGHT_BG   = "#F5F7FA"

BOX_W  = 2.2
BOX_H  = 0.52
RADIUS = 0.08
FS     = 9.5
FS_SM  = 8.0
FS_HDR = 10.5


def box(ax, cx, cy, label, sublabel=None,
        color=C_LAYER, text_color=WHITE, w=BOX_W, h=BOX_H):
    rect = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={RADIUS}",
        linewidth=1.2, edgecolor=color,
        facecolor=color, zorder=3,
    )
    ax.add_patch(rect)
    if sublabel:
        ax.text(cx, cy + 0.07, label,  ha="center", va="center",
                fontsize=FS, color=text_color, fontweight="bold", zorder=4)
        ax.text(cx, cy - 0.10, sublabel, ha="center", va="center",
                fontsize=FS_SM - 0.5, color=text_color, alpha=0.88, zorder=4,
                style="italic")
    else:
        ax.text(cx, cy, label, ha="center", va="center",
                fontsize=FS, color=text_color, fontweight="bold", zorder=4)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=C_ARROW,
            lw=1.4,
            mutation_scale=12,
        ),
        zorder=2,
    )


def bracket(ax, x, y_top, y_bot, label, color):
    ax.annotate(
        "", xy=(x, y_bot), xytext=(x, y_top),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                        mutation_scale=14),
        zorder=2,
    )


def draw():
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.5, 9.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(LIGHT_BG)
    ax.set_facecolor(LIGHT_BG)

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.text(5.5, 8.7, "Two-Tower Recommendation Model",
            ha="center", va="center", fontsize=15, fontweight="bold",
            color="#1A237E")
    ax.text(5.5, 8.35, "Amazon Reviews · 98,908 users · 26,355 items · embed_dim=64",
            ha="center", va="center", fontsize=8.5, color="#607D8B")

    # ── Tower background panels ───────────────────────────────────────────────
    for cx, label in [(2.5, "USER TOWER"), (8.5, "ITEM TOWER")]:
        panel = FancyBboxPatch(
            (cx - 1.5, 0.35), 3.0, 7.4,
            boxstyle="round,pad=0.0,rounding_size=0.15",
            linewidth=1.5, edgecolor="#B0BEC5",
            facecolor="#ECEFF1", zorder=1,
        )
        ax.add_patch(panel)
        ax.text(cx, 7.6, label, ha="center", va="center",
                fontsize=FS_HDR, fontweight="bold", color=C_HEADER, zorder=4)

    # ── Column definitions ────────────────────────────────────────────────────
    COLS = {
        "user": 2.5,
        "item": 8.5,
    }
    ROWS = {          # y-centres, top → bottom
        "input":  7.0,
        "embed":  5.95,
        "lin1":   4.9,
        "lin2":   3.85,
        "norm":   2.8,
        "emb_out": 1.9,
    }

    for side, cx in COLS.items():
        is_user = side == "user"

        # Input ID box
        id_label = "user_id  (string)" if is_user else "item_id  (string)"
        box(ax, cx, ROWS["input"], id_label, color=C_INPUT, w=2.6)

        # Embedding
        n = "nn.Embedding(98908, 64)" if is_user else "nn.Embedding(26355, 64)"
        box(ax, cx, ROWS["embed"], "Embedding", n, color=C_EMBED, w=2.6)

        # Linear + ReLU
        box(ax, cx, ROWS["lin1"], "Linear + ReLU",
            "nn.Linear(64 → 128)", color=C_LAYER, w=2.6)

        # Linear
        box(ax, cx, ROWS["lin2"], "Linear",
            "nn.Linear(128 → 64)", color=C_LAYER, w=2.6)

        # L2 Normalise
        box(ax, cx, ROWS["norm"], "L2 Normalize",
            "F.normalize(dim=1)", color=C_NORM, w=2.6)

        # Output label
        lbl = "user_emb (64-d unit vector)" if is_user else "item_emb (64-d unit vector)"
        ax.text(cx, ROWS["emb_out"], lbl, ha="center", va="center",
                fontsize=8.0, color="#37474F", fontstyle="italic", zorder=4)

        # Vertical arrows inside tower
        gap = BOX_H / 2 + 0.04
        for top, bot in [("input","embed"), ("embed","lin1"),
                          ("lin1","lin2"), ("lin2","norm")]:
            arrow(ax, cx, ROWS[top] - gap, cx, ROWS[bot] + gap)
        arrow(ax, cx, ROWS["norm"] - gap, cx, ROWS["emb_out"] + 0.12)

    # ── Dot product ───────────────────────────────────────────────────────────
    DOT_Y = 1.1
    box(ax, 5.5, DOT_Y, "Dot Product  (= cosine sim)",
        "user_emb · item_emb.T", color=C_DOT, w=3.6)

    # Arrows from towers to dot product
    arrow(ax, COLS["user"], ROWS["emb_out"] - 0.12, 4.0, DOT_Y + BOX_H / 2)
    arrow(ax, COLS["item"], ROWS["emb_out"] - 0.12, 7.0, DOT_Y + BOX_H / 2)

    # ── BPR loss ──────────────────────────────────────────────────────────────
    LOSS_Y = 0.1
    box(ax, 3.6, LOSS_Y, "BPR Loss",
        "− log σ(score(pos) − score(neg))", color=C_LOSS, w=3.6)
    arrow(ax, 4.5, DOT_Y - BOX_H / 2, 4.0, LOSS_Y + BOX_H / 2)
    ax.text(3.1, LOSS_Y - 0.42, "Training only", ha="center",
            fontsize=7.5, color=C_LOSS, style="italic")

    # ── Inference box ─────────────────────────────────────────────────────────
    INF_Y = 0.1
    infer = FancyBboxPatch(
        (6.5, INF_Y - 0.38), 3.2, 0.76,
        boxstyle="round,pad=0.0,rounding_size=0.1",
        linewidth=1.5, edgecolor=C_INFER,
        facecolor="#E8F5E9", zorder=3,
    )
    ax.add_patch(infer)
    ax.text(8.1, INF_Y + 0.13, "Inference (O(1) per request)",
            ha="center", va="center", fontsize=8.5,
            fontweight="bold", color=C_INFER, zorder=4)
    ax.text(8.1, INF_Y - 0.13,
            "Pre-compute all item embeddings at startup\n"
            "Per request: user_emb × items → top-K",
            ha="center", va="center", fontsize=7.5,
            color="#388E3C", zorder=4)
    arrow(ax, 6.5, DOT_Y - BOX_H / 2, 7.5, INF_Y + 0.38)

    plt.tight_layout(pad=0.3)
    out = "images/model_architecture.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    draw()
