"""Coach-facing visuals.

1. formation_change_figure(before, after): tactics-board view of the current vs. recommended formation,
   with arrows for the players who move.
2. options_figure(actions, baseline): how often each possible change worked in similar past situations,
   compared with making no change.

Both use matplotlib only and the same pitch convention as the rest of the project
(our team attacks left -> right).
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

L, W = 105, 68                       # metres
GRASS, LINE = "#1c1630", "#b9a8f0"          # dark violet tactics board, lavender lines
# dark card to match the app's dark theme (figures are images: they do not follow the theme by themselves)
CARD, INK, MUTED, GRID = "#15121f", "#ece8f6", "#a99fc4", "#2a2340"
BEFORE, AFTER, MOVED = "#cfc8e3", "#ffffff", "#ffc94d"
LEVEL_COLOUR = {"high": "#a78bfa", "medium": "#e0a030", "low": "#5d5873", "insufficient evidence": "#3a3450"}
RC = {"text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
      "axes.edgecolor": GRID, "legend.labelcolor": INK}
SHORT = {
    "shape_change_attacking": "Formation change, more attacking",
    "shape_change_defensive": "Formation change, more defensive",
    "shape_change_neutral": "Formation change, same balance",
    "subs_only_attacking": "Attacking substitutions",
    "subs_only_defensive": "Defensive substitutions",
    "subs_only_neutral": "Like-for-like substitutions",
}


# ------------------------------------------------------------------ formation geometry
def parse_formation(f: str | None) -> list[int] | None:
    if not f or not re.fullmatch(r"\d(-\d){2,4}", str(f)):
        return None
    lines = [int(x) for x in str(f).split("-")]
    return lines if sum(lines) == 10 else None


def formation_positions(f: str) -> np.ndarray:
    """(10, 2) outfield positions on a 105 x 68 pitch, lines evenly spread from defence to attack."""
    lines = parse_formation(f)
    xs = np.linspace(22, 82, len(lines))
    pts = []
    for x, k in zip(xs, lines):
        for j in range(k):
            pts.append((x, W * (j + 1) / (k + 1)))
    return np.array(pts)


def _pitch(ax):
    ax.add_patch(Rectangle((-3, -3), L + 6, W + 6, fc=GRASS, ec="none", zorder=0))
    kw = dict(fill=False, ec=LINE, lw=1.4, zorder=1)
    ax.add_patch(Rectangle((0, 0), L, W, **kw))
    ax.plot([L / 2, L / 2], [0, W], c=LINE, lw=1.4, zorder=1)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, **kw))
    for x0, flip in ((0, 1), (L, -1)):
        ax.add_patch(Rectangle((x0 if flip == 1 else x0 - 16.5, (W - 40.3) / 2), 16.5, 40.3, **kw))
        ax.add_patch(Rectangle((x0 if flip == 1 else x0 - 5.5, (W - 18.3) / 2), 5.5, 18.3, **kw))
        ax.add_patch(Arc((x0 + flip * 11, W / 2), 18.3, 18.3, theta1=-53 if flip == 1 else 127,
                         theta2=53 if flip == 1 else 233, ec=LINE, lw=1.4, zorder=1))
    ax.set_xlim(-3, L + 3); ax.set_ylim(W + 3, -3); ax.set_aspect("equal"); ax.axis("off")


def _players(ax, pts, colour, size=230, edge="#120e1f", z=3):
    ax.scatter(pts[:, 0], pts[:, 1], s=size, c=colour, edgecolors=edge, linewidths=1.2, zorder=z)
    ax.scatter([5], [W / 2], s=size, c="#9fd3ff", edgecolors=edge, linewidths=1.2, zorder=z)   # goalkeeper


def formation_change_figure(before: str | None, after: str | None, note: str | None = None):
    """Tactics-board: current shape (grey) -> recommended shape (white); movers in yellow with arrows.
    If the current formation is unknown, only the recommended shape is drawn.
    If before == after (substitutions only), the shape is drawn as 'keep' with `note` underneath."""
    if parse_formation(after) is None:
        return None
    a = formation_positions(after)
    with plt.rc_context(RC):
        return _formation_change(before, after, note, a)


def _formation_change(before, after, note, a):
    fig, ax = plt.subplots(figsize=(7.2, 4.9), dpi=150)
    fig.patch.set_facecolor(CARD)   # solid light card: readable in light AND dark theme
    _pitch(ax)
    if parse_formation(before) is not None and before != after:
        b = formation_positions(before)
        r, c = linear_sum_assignment(np.linalg.norm(b[:, None] - a[None], axis=2))
        moved = np.linalg.norm(b[r] - a[c], axis=1) > 6
        for (x0, y0), (x1, y1), m in zip(b[r], a[c], moved):
            if m:
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                            arrowprops=dict(arrowstyle="-|>", color=MOVED, lw=2, shrinkA=7, shrinkB=9))
        ax.scatter(b[r][moved, 0], b[r][moved, 1], s=230, facecolors="none", edgecolors=BEFORE,
                   linewidths=1.4, linestyle="--", zorder=2)
        colours = np.where(moved, MOVED, AFTER)
        _players(ax, a[c], colours)
        title = f"{before}  →  {after}"
        n = int(moved.sum())
        sub = f"{n} player{'s' if n != 1 else ''} change position (yellow). Attacking direction →"
    else:
        _players(ax, a, AFTER)
        title = f"Keep the {after} shape" if before == after else f"Recommended shape: {after}"
        sub = (note + ". " if note else "") + "Attacking direction →"
    ax.text(L / 2, -7.5, title, ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    ax.text(L / 2, W + 6.5, sub, ha="center", va="top", fontsize=9, color=MUTED)
    ax.set_ylim(W + 9, -10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ options chart
def options_figure(actions, baseline: dict):
    """Horizontal bars: success rate of each change in similar past situations (with 90% interval),
    against the no-change baseline (dashed line)."""
    if actions is None or not len(actions):
        return None
    with plt.rc_context(RC):
        return _options(actions, baseline)


def _options(actions, baseline):
    d = actions.iloc[::-1]                                  # best on top
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(d) + 1.5), dpi=150)
    fig.patch.set_facecolor(CARD); ax.set_facecolor(CARD)   # readable in light AND dark theme
    colours = [LEVEL_COLOUR.get(l, "#9aa5a0") for l in d["confidence_level"]]
    use_model = "model_p" in d and "model_p" in baseline
    bar = d["model_p"] if use_model else d["success_rate"]
    ax.barh(y, bar * 100, color=colours, height=0.58, zorder=2)
    if use_model:   # bar = model estimate; dot = rate in the retrieved past cases (with 90% interval)
        ax.errorbar(d["success_rate"] * 100, y, xerr=[(d["success_rate"] - d["ci90_low"]) * 100,
                                                      (d["ci90_high"] - d["success_rate"]) * 100],
                    fmt="o", color=INK, ms=4, elinewidth=1, capsize=3, alpha=.6, zorder=3)
    else:
        ax.errorbar(d["success_rate"] * 100, y, xerr=[(d["success_rate"] - d["ci90_low"]) * 100,
                                                      (d["ci90_high"] - d["success_rate"]) * 100],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=3, alpha=.55, zorder=3)
    base = (baseline["model_p"] if use_model else baseline["rate"]) * 100
    ax.axvline(base, color=INK, ls="--", lw=1.3, zorder=4)
    ax.text(base, -0.55, f" no change: {base:.0f}%", va="top", ha="left", fontsize=8.5,
            color=INK, fontweight="bold", zorder=5)
    ax.set_ylim(-0.95, len(d) - 0.45)
    labels = [f"{SHORT.get(a, a)}\n{int(k)}/{int(n)} improved" for a, k, n in
              zip(d["action_type"], d["n_improved"], d["n_cases"])]
    ax.set_yticks(y, labels, fontsize=8.5)
    for yi, (rate, lvl) in enumerate(zip(bar, d["confidence_level"])):
        ax.text(1.5, yi, f"{rate * 100:.0f}%", va="center", ha="left", fontsize=8.5,
                color="#120e1f" if lvl in ("high", "medium") else INK, fontweight="bold", zorder=5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Chance of a better next 15 minutes (%) — bar: model estimate, dot: past similar cases"
                  if use_model else "Improved in the next 15 minutes (%)", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color=GRID, lw=.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LEVEL_COLOUR.values()]
    ax.legend(handles, [f"{k} confidence" if k != "insufficient evidence" else k for k in LEVEL_COLOUR],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.32 if len(d) < 4 else -0.18),
              ncol=4, frameon=False)
    ax.set_title("Options compared with making no change" if use_model else "What worked in similar past situations",
                 fontsize=11, fontweight="bold", loc="left")
    fig.tight_layout()
    return fig
