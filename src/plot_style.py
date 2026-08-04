"""Shared chart style: palette + axis chrome for all project figures.

Colors follow a validated categorical/sequential palette (CVD-checked):
marks carry series color; text stays in ink tokens; grid/axes recessive.
"""

import matplotlib
import matplotlib.pyplot as plt

# Surfaces & ink
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

# Categorical slots (fixed order, never cycled ad hoc)
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"

# Sequential blue steps (ordinal-safe from step 250 on the light surface)
BLUE_STEPS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]


def style_axis(ax, integer_x: bool = False) -> None:
    """Recessive chrome: hairline grid, no top/right spines, muted ticks."""
    if integer_x:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=1, alpha=1.0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK)


def new_figure(width: float, height: float, ncols: int = 1):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height))
    fig.patch.set_facecolor(SURFACE)
    return fig, axes
