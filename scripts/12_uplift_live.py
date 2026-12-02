"""Train and evaluate the LIVE uplift model: only inputs the coach gives in the app.

Inputs: minute, score, the 5 quick questions (3 levels each, exactly as the app maps them), red cards,
home/away. Training rows get 20% random "don't know" answers so the model also works with gaps.

Evaluation (leave-match-out, 5 groups) on the same decisions as backtest_mcq.csv:
  - retrieval with MCQ answers (current app)        vs   live uplift model
  - robustness: the coach skips half of the questions
  - check: does the model's "no change" probability agree with the real no-change cases?

Usage:  python scripts/12_uplift_live.py
Output: data/eval/uplift_live_metrics.json, data/models/uplift_live.joblib
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mcq import MCQ  # noqa: E402
from retrieval import load_cases  # noqa: E402
from uplift import LIVE_MODEL_FILE, LIVE_STATE, UpliftModel, coach_view, out_of_fold  # noqa: E402

EVAL = ROOT / "data" / "eval"


def scores(y, p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return {"auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p), "accuracy": accuracy_score(y, (p >= .5).astype(int))}


def main():
    df = load_cases(ROOT / "data" / "processed" / "cases.csv")
    mcq = MCQ(df)
    print("building the coach's view of every case ...", flush=True)
    test_view = coach_view(df, mcq, mask_prob=0.0)
    train_view = coach_view(df, mcq, mask_prob=0.2, seed=1)
    half_view = coach_view(df, mcq, mask_prob=0.5, seed=2)

    oof = out_of_fold(test_view, state_cols=LIVE_STATE, train_df=train_view)
    oof_half = out_of_fold(half_view, state_cols=LIVE_STATE, train_df=train_view)

    bt = pd.read_csv(EVAL / "backtest_mcq.csv").dropna(subset=["p_system"])
    m = bt.merge(oof, on="case_id").merge(oof_half[["case_id", "p_model"]].rename(columns={"p_model": "p_half"}), on="case_id")
    y = m["improved"]
    res = {"n": len(m),
           "retrieval with MCQ (current app)": scores(y, m["p_system"]),
           "live uplift model (all questions answered)": scores(y, m["p_model"]),
           "live uplift model (coach skips half)": scores(y, m["p_half"])}
    print(f"\n=== same {len(m)} decisions, coach's inputs only (leave-match-out) ===")
    print(f"{'predictor':46s} {'AUC':>6s} {'Brier':>7s} {'Acc':>7s}")
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:46s} {v['auc']:6.3f} {v['brier']:7.4f} {v['accuracy']:7.1%}")

    # calibration of the 'no change' estimate against real no-change cases
    ctrl = df[df.is_control].merge(oof, on="case_id")
    res["no_change_check"] = {"model_mean_p_no_change": ctrl["p_model_no_change"].mean(),
                              "observed_no_change_improved": ctrl["improved"].mean()}
    iv = df[~df.is_control].merge(oof, on="case_id")
    iv["uplift_taken"] = iv["p_model"] - iv["p_model_no_change"]
    res["mean_uplift_of_real_changes"] = iv["uplift_taken"].mean()
    hi, lo = iv[iv.uplift_taken >= iv.uplift_taken.quantile(.75)], iv[iv.uplift_taken <= iv.uplift_taken.quantile(.25)]
    res["uplift_top_quarter_improved"], res["uplift_bottom_quarter_improved"] = hi.improved.mean(), lo.improved.mean()
    print(f"\nno-change check: model says {res['no_change_check']['model_mean_p_no_change']:.1%}, "
          f"real no-change cases improved {res['no_change_check']['observed_no_change_improved']:.1%}")
    print(f"real changes: mean predicted uplift {res['mean_uplift_of_real_changes'] * 100:+.1f} points | "
          f"top-25% uplift improved {hi.improved.mean():.1%} vs bottom-25% {lo.improved.mean():.1%}")

    (EVAL / "uplift_live_metrics.json").write_text(json.dumps(res, indent=1, default=float))
    UpliftModel.fit(train_view, LIVE_STATE).save(LIVE_MODEL_FILE)
    print(f"\nsaved {LIVE_MODEL_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
