"""Recompute team-shape features from the CV player positions (output of the Colab notebook).

Input : data/cv/positions/*.csv   (clip, frame, track_id, role, team, x_cm, y_cm, ...)
         x_cm/y_cm are on the Roboflow pitch template: 12000 x 7000 cm, origin at a corner.
Output: data/cv/features/*.json   {"clip", "teams": {"L": {...}, "R": {...}}}
         L = team defending the x=0 end, R = the other team. Features are in StatsBomb units
         with each team oriented to attack towards x=120, exactly like the 360 case base.

Usage: python scripts/06_cv_features.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import aggregate_shapes, assign_sides, shape_from_positions  # noqa: E402

CV = ROOT / "data" / "cv"
PITCH_LENGTH_CM, PITCH_WIDTH_CM = 12000, 7000


def clip_features(df: pd.DataFrame) -> dict:
    df = df[df.team >= 0].copy()
    df["x01"] = df.x_cm / PITCH_LENGTH_CM
    df["y01"] = df.y_cm / PITCH_WIDTH_CM
    df = df[df.x01.between(-0.05, 1.05) & df.y01.between(-0.05, 1.05)]  # drop wild homography points
    players = df[df.role == "player"]
    sides = assign_sides(players.groupby("team").x01.mean().to_dict())
    out = {}
    for team, side in sides.items():
        t = players[players.team == team]
        X, Y = t.x01 * 120, t.y01 * 80
        if side == "R":                      # orient: every team attacks towards x = 120
            X, Y = 120 - X, 80 - Y
        t = t.assign(X=X, Y=Y)
        shapes = [shape_from_positions(g[["X", "Y"]].values) for _, g in t.groupby("frame")]
        out[side] = {"team_id": int(team), **aggregate_shapes(shapes),
                     "players_per_frame": float(t.groupby("frame").size().median())}
    return out


def main():
    rows = []
    src = CV / "positions_v2" if (CV / "positions_v2").exists() else CV / "positions"   # v2 = no-tracker run
    (CV / "features").mkdir(parents=True, exist_ok=True)
    print("reading", src)
    for f in sorted(src.glob("*.csv")):
        df = pd.read_csv(f)
        teams = clip_features(df) if len(df) else {}
        (CV / "features" / f"{f.stem}.json").write_text(json.dumps({"clip": f.stem, "teams": teams}, indent=1))
        rows.append({"clip": f.stem, "sides": "".join(sorted(teams)),
                     **{f"{s}_{k}": v.get(k) for s, v in teams.items() for k in ("n_frames", "players_per_frame", "width", "line_height")}})
    s = pd.DataFrame(rows)
    print(f"clips: {len(s)} | sides found: {s.sides.value_counts().to_dict()}")
    usable = ((s.get("L_n_frames", 0) >= 10) & (s.get("R_n_frames", 0) >= 10)).sum()
    print(f"clips with >=10 usable frames for BOTH teams: {usable}")
    print(s.filter(regex="n_frames|players_per_frame|width").describe().round(1).to_string())


if __name__ == "__main__":
    main()
