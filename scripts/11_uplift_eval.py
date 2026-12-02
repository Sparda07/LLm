"""Train and evaluate the uplift model (step 2 of the accuracy work), then save it for the app.

1. Out-of-fold (leave-match-out, 5 groups) predictions for every case.
2. Compare on EXACTLY the backtest query set (data/eval/backtest_full.csv):
     retrieval statistics  vs  uplift model  vs  blend (average of both)
3. "Which change": do teams whose real change matched the model's best action improve more often?
4. Fit on all data and save to data/models/uplift.joblib (used by the app).

Usage:  python scripts/11_uplift_eval.py
Output: data/eval/uplift_oof.csv, data/eval/uplift_metrics.json, data/models/uplift.joblib
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retrieval import load_cases  # noqa: E402
from uplift import UpliftModel, out_of_fold  # noqa: E402

EVAL = ROOT / "data" / "eval"


def scores(y, p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return {"auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p), "accuracy": accuracy_score(y, (p >= .5).astype(int))}


def main():
    df = load_cases(ROOT / "data" / "processed" / "cases.csv")
    print(f"training data: {len(df)} cases ({(~df.is_control).sum()} changes, {df.is_control.sum()} no-change)")
    oof = out_of_fold(df)
    oof.to_csv(EVAL / "uplift_oof.csv", index=False)

    bt = pd.read_csv(EVAL / "backtest_full.csv").dropna(subset=["p_system"])
    m = bt.merge(oof, on="case_id", how="inner")
    m["p_blend"] = (m["p_system"] + m["p_model"]) / 2
    y = m["improved"]
    res = {"n": len(m)}
    for name, col in [("retrieval (current system)", "p_system"), ("uplift model", "p_model"),
                      ("blend (average)", "p_blend"), ("ablation: situation only", "p_no_change_similar")]:
        res[name] = scores(y, m[col])
    print(f"\n=== same {len(m)} backtest decisions (leave-match-out) ===")
    print(f"{'predictor':30s} {'AUC':>7s} {'Brier':>8s} {'Accuracy':>9s}")
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:30s} {v['auc']:7.3f} {v['brier']:8.4f} {v['accuracy']:9.1%}")

    # does the model separate the CHANGES? (observational, like the retrieval analysis)
    iv = df[~df.is_control].merge(oof, on="case_id")
    follow = iv[iv.action_type == iv.model_best]
    other = iv[iv.action_type != iv.model_best]
    pos = iv[iv.model_best_uplift > 0.05]
    res["followed_model_best"] = {"n": len(follow), "improved": follow.improved.mean()}
    res["did_something_else"] = {"n": len(other), "improved": other.improved.mean()}
    # within-situation: does the model's uplift for the TAKEN action predict success better than the situation alone?
    iv["uplift_taken"] = iv["p_model"] - iv["p_model_no_change"]
    hi, lo = iv[iv.uplift_taken >= iv.uplift_taken.quantile(.75)], iv[iv.uplift_taken <= iv.uplift_taken.quantile(.25)]
    res["uplift_top_quarter_improved"] = hi.improved.mean()
    res["uplift_bottom_quarter_improved"] = lo.improved.mean()
    print(f"\nreal change == model's best change: {follow.improved.mean():.1%} improved (n={len(follow)}) | "
          f"other changes: {other.improved.mean():.1%} (n={len(other)})")
    print(f"changes with the highest predicted uplift (top 25%): {hi.improved.mean():.1%} improved | "
          f"lowest 25%: {lo.improved.mean():.1%}")
    print(f"situations where the model sees a clear gain (uplift > 5 points): {len(pos)} cases")

    (EVAL / "uplift_metrics.json").write_text(json.dumps(res, indent=1, default=float))
    model = UpliftModel.fit(df)
    model.save()
    print("\nsaved data/models/uplift.joblib (trained on all cases)")


if __name__ == "__main__":
    main()
