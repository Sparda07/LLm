"""Team-shape feature accuracy of the CV pipeline, on the laptop (no Colab needed).

Needs (from the Colab notebook, step 6):
  data/cv/positions_v2/*.csv           CV player positions (pitch template, cm)
  data/cv/gt_positions/*.csv           SoccerNet-GSR ground truth on the same sampled frames (metres, centre origin)
  data/cv/eval_v2/axis_convention.json {"flip_x": bool, "flip_y": bool}

Uses src/features.py, i.e. EXACTLY the feature code of the case base, so any change to the features
(e.g. the robust 10-90 percentile width/depth) can be evaluated here immediately.

Usage:  python scripts/09_cv_feature_eval.py
Output: data/cv/eval_v2/feature_error_table_local.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import SHAPE_FEATURES, aggregate_shapes, assign_sides, shape_from_positions  # noqa: E402

CV = ROOT / "data" / "cv"


def team_features(df: pd.DataFrame) -> dict:
    """df: frame, role, team, x01, y01 -> {'L'|'R': features}, each team oriented to attack x=120."""
    df = df[(df.team >= 0) & df.x01.between(-0.05, 1.05) & df.y01.between(-0.05, 1.05)]
    pl = df[df.role == "player"]
    out = {}
    for tm, side in assign_sides(pl.groupby("team").x01.mean().to_dict()).items():
        t = pl[pl.team == tm]
        X, Y = t.x01 * 120, t.y01 * 80
        if side == "R":
            X, Y = 120 - X, 80 - Y
        shapes = [shape_from_positions(g[["X", "Y"]].values) for _, g in t.assign(X=X.values, Y=Y.values).groupby("frame")]
        out[side] = aggregate_shapes(shapes)
    return out


def main():
    gt_dir = CV / "gt_positions"
    if not gt_dir.exists():
        sys.exit("data/cv/gt_positions/ not found: run step 6 of the Colab notebook and download it.")
    axis = json.loads((CV / "eval_v2" / "axis_convention.json").read_text())
    rows = []
    for gf in sorted(gt_dir.glob("*.csv")):
        cvf = CV / "positions_v2" / gf.name
        if not cvf.exists():
            continue
        gt, cv = pd.read_csv(gf), pd.read_csv(cvf)
        gt = gt[gt.frame.isin(set(cv.frame))]
        x, y = cv.x_cm / 12000, cv.y_cm / 7000
        if axis["flip_x"]: x = 1 - x
        if axis["flip_y"]: y = 1 - y
        f_cv = team_features(cv.assign(x01=x.values, y01=y.values))
        f_gt = team_features(gt.assign(x01=((gt.x_m + 52.5) / 105).values, y01=((gt.y_m + 34) / 68).values))
        for side in "LR":
            for f in SHAPE_FEATURES:
                a, b = f_cv.get(side, {}).get(f, np.nan), f_gt.get(side, {}).get(f, np.nan)
                rows.append({"clip": gf.stem, "side": side, "feature": f, "cv_val": a, "gt_val": b})
    r = pd.DataFrame(rows).dropna()
    r["err"] = r["cv_val"] - r["gt_val"]   # ('gt' would clash with DataFrame.gt)
    tab = r.groupby("feature").agg(MAE=("err", lambda e: e.abs().mean()), bias=("err", "mean"),
                                   median_AE=("err", lambda e: e.abs().median()), gt_mean=("gt_val", "mean")).reset_index()
    tab["rel_err_pct"] = 100 * tab.MAE / tab.gt_mean
    tab.round(2).to_csv(CV / "eval_v2" / "feature_error_table_local.csv", index=False)
    print(f"clips: {r['clip'].nunique()}")
    print(tab.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
