"""Positional (shape) features shared by BOTH sides of the system.

The same functions are applied to:
  * StatsBomb 360 freeze frames  (historical case base)
  * CV-derived player positions  (live query from broadcast video)

so that query and cases live in one feature space.

Coordinate convention (StatsBomb pitch): x in [0,120] along the pitch,
y in [0,80] across it, and the team being described attacks towards x=120.
CV output must be converted to this convention before calling these functions.
"""
from __future__ import annotations

import numpy as np

SHAPE_FEATURES = ["width", "depth", "centroid_x", "compactness", "line_height"]
MIN_PLAYERS = 6  # need at least this many outfield players visible for a usable frame


def shape_from_positions(xy: np.ndarray) -> dict | None:
    """xy: (n, 2) array of one team's OUTFIELD player positions in a single frame."""
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or len(xy) < MIN_PLAYERS:
        return None
    x, y = xy[:, 0], xy[:, 1]
    centroid = xy.mean(axis=0)
    deepest = np.sort(x)[:3]  # approx. defensive line: mean x of the 3 deepest outfield players
    # width/depth = 10th-90th percentile spread, not max-min: one badly placed player (common with CV
    # homography errors on far-away players) would otherwise inflate the value. CV v1/v2 showed depth
    # over-estimated by ~9 units with max-min.
    return {
        "width": float(np.percentile(y, 90) - np.percentile(y, 10)),
        "depth": float(np.percentile(x, 90) - np.percentile(x, 10)),
        "centroid_x": float(centroid[0]),
        "compactness": float(np.linalg.norm(xy - centroid, axis=1).mean()),
        "line_height": float(deepest.mean()),
    }


def assign_sides(team_mean_x: dict) -> dict:
    """Which end each team defends, decided JOINTLY for the two teams.

    Goal-side principle: the defending team positions itself between the ball and its own goal,
    and the attacking team is in front of it, so over a clip the team defending the left end
    (x=0) has the smaller mean x. team_mean_x = {team_id: mean x in [0, 1]} -> {team_id: 'L'/'R'}.
    With one visible team, fall back to its own half."""
    teams = sorted(team_mean_x, key=team_mean_x.get)
    if len(teams) == 1:
        return {teams[0]: "L" if team_mean_x[teams[0]] < 0.5 else "R"}
    return {teams[0]: "L", teams[-1]: "R"}


def aggregate_shapes(frames: list[dict]) -> dict:
    """Median of per-frame shape features over a time window (robust to noisy frames)."""
    out = {}
    for f in SHAPE_FEATURES:
        vals = [fr[f] for fr in frames if fr is not None]
        out[f] = float(np.median(vals)) if vals else np.nan
    out["n_frames"] = sum(fr is not None for fr in frames)
    return out
