"""The figures and the bot logo use the purple/dark palette (no green left)."""
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import visuals  # noqa: E402


def _hex(c):
    return mcolors.to_hex(c)


def test_palette_has_no_green():
    assert visuals.GRASS == "#1c1630"
    assert visuals.CARD == "#15121f"
    assert visuals.LEVEL_COLOUR["high"] == "#a78bfa"


def test_figures_render_on_purple_card():
    board = visuals.formation_change_figure("4-4-2", "4-3-3")
    acts = pd.DataFrame({"action_type": ["subs_only_attacking", "shape_change_attacking"],
                         "success_rate": [.45, .40], "ci90_low": [.30, .25], "ci90_high": [.60, .55],
                         "n_improved": [9, 8], "n_cases": [20, 20], "confidence_level": ["high", "medium"]})
    chart = visuals.options_figure(acts, {"rate": .3})
    assert _hex(board.get_facecolor()) == "#15121f"
    assert _hex(chart.get_facecolor()) == "#15121f"


def test_logo_is_purple():
    svg = (ROOT / "assets" / "bot.svg").read_text(encoding="utf-8")
    assert "#22c06a" not in svg
    assert "#8b5cf6" in svg
