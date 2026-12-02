"""Backtest: how accurate are the system's predictions? (leave-one-match-out)

For every real historical tactical change in the 2nd half, we hide that whole match from the
knowledge base, ask the system about the situation just before the change, and compare what it
predicted with what really happened in the next 15 minutes.

Questions answered:
  1. Prediction accuracy  - the system gives P(improve) for the change the coach actually made.
                            Is it better than simple baselines? (Brier score, AUC, log loss)
  2. Calibration          - when the system says 60%, does it happen ~60% of the time? (reliability table/plot)
  3. Following the advice - did teams that happened to do what the system recommends improve more often
                            than teams that did something else? (observational, not causal)
  4. Retrieval quality    - are the retrieved cases really similar? (same goal difference, minute gap)
  5. Sanity tests         - impossible situations (e.g. 1-7 at 80') must not look winnable.

Usage:  python scripts/07_evaluate.py [full|cv]      (default: both)
Output: data/eval/backtest_<fset>.csv, data/eval/metrics.json, data/eval/reliability_<fset>.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mcq import MCQ  # noqa: E402
from recommender import recommend  # noqa: E402
from retrieval import CaseIndex, load_cases  # noqa: E402

OUT = ROOT / "data" / "eval"
OUT.mkdir(parents=True, exist_ok=True)


N_NEW_QUERIES = 1000   # sample of 2nd-half decisions from matches WITHOUT 360 (keeps runtime reasonable)


def run_backtest(idx, df, fset):
    q_all = df[(~df.is_control) & (df.minute >= 45)]
    if fset == "cv" and "has_360" in df:
        queries = q_all[q_all.has_360]      # team shape exists only for 360 matches
    elif "has_360" in df:
        # all decisions from 360 matches (the same query set as before the data expansion -> fair comparison)
        # + a fixed random sample from the newly added matches
        q360, qnew = q_all[q_all.has_360], q_all[~q_all.has_360]
        queries = pd.concat([q360, qnew.sample(min(N_NEW_QUERIES, len(qnew)), random_state=0)])
    else:
        queries = q_all
    rows = []
    mcq = MCQ(df) if fset == "mcq" else None
    for _, q in queries.iterrows():
        if mcq is not None:
            # what the coach would click, simulated from the TRUE statistics (3 levels per question)
            state = {k: q[k] for k in ("minute", "goals_for", "goals_against", "goal_diff", "game_state")}
            state.update(mcq.answers_to_state(mcq.simulate(q.to_dict())))
        else:
            state = q.to_dict()
        rec = recommend(idx, state, fset, exclude_match=int(q.match_id), cases=df, use_model=False)
        other = df[df.match_id != q.match_id]
        a = rec.actions.set_index("action_type") if len(rec.actions) else pd.DataFrame()
        best = rec.best or {}
        rows.append({
            "case_id": q.case_id, "match_id": q.match_id, "has_360": bool(q.get("has_360", True)),
            "struggling": q.struggling, "minute": q.minute,
            "goal_diff": q.goal_diff, "action_taken": q.action_type, "improved": int(q.improved),
            # system prediction for the action actually taken
            "p_system": a.loc[q.action_type, "success_rate"] if q.action_type in a.index else np.nan,
            "n_support": a.loc[q.action_type, "n_cases"] if q.action_type in a.index else 0,
            "level_taken": a.loc[q.action_type, "confidence_level"] if q.action_type in a.index else "none",
            # baselines (also leave-one-match-out)
            "p_action_avg": other[(~other.is_control) & (other.action_type == q.action_type)].improved.mean(),
            "p_global": other[~other.is_control].improved.mean(),
            "p_no_change_similar": rec.baseline["rate"],
            # recommendation
            "recommended": best.get("action_type"), "rec_level": best.get("confidence_level", "none"),
            # retrieval quality
            "ret_same_gd": float((rec.evidence.goal_diff == q.goal_diff).mean()) if len(rec.evidence) else np.nan,
            "ret_minute_gap": float((rec.evidence.minute - q.minute).abs().mean()) if len(rec.evidence) else np.nan,
            "ret_distance": float(rec.evidence.distance.mean()) if len(rec.evidence) else np.nan,
        })
    return pd.DataFrame(rows)


def prob_metrics(y, p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


def reliability(y, p, bins=(0, .3, .4, .5, .6, .7, 1.01)):
    t = pd.DataFrame({"y": y, "p": p})
    t["bin"] = pd.cut(t.p, bins, right=False)
    return t.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()


def plot_reliability(rel, fset):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=150)
    ax.plot([0, 1], [0, 1], ls="--", c="#9aa5a0", label="perfect calibration")
    ax.plot(rel.predicted, rel.actual, "o-", c="#1f7a4d", label="FootballMind")
    for _, r in rel.iterrows():
        ax.annotate(f"n={r.n}", (r.predicted, r.actual), textcoords="offset points", xytext=(5, -10), fontsize=7)
    ax.set_xlabel("Predicted probability of improving"); ax.set_ylabel("Observed rate of improving")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.set_title(f"Calibration ({fset} features)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f"reliability_{fset}.png"); plt.close(fig)


SANITY = [  # (situation, what must hold)
    ({"minute": 80, "goals_for": 1, "goals_against": 7}, "p_avoid_defeat <= 0.05"),
    ({"minute": 85, "goals_for": 0, "goals_against": 3}, "p_avoid_defeat <= 0.05"),
    ({"minute": 88, "goals_for": 0, "goals_against": 2}, "p_avoid_defeat <= 0.15"),
    ({"minute": 30, "goals_for": 0, "goals_against": 0}, "p_avoid_defeat >= 0.5"),
    ({"minute": 75, "goals_for": 3, "goals_against": 0}, "p_avoid_defeat >= 0.95"),
]


def main():
    fsets = sys.argv[1:] or ["full", "cv", "context", "mcq"]
    idx, df = CaseIndex(ROOT / "data" / "chroma"), load_cases(ROOT / "data" / "processed" / "cases.csv")
    # keep results of feature sets that are not re-run this time
    metrics = json.loads((OUT / "metrics.json").read_text()) if (OUT / "metrics.json").exists() else {}
    for fset in fsets:
        bt = run_backtest(idx, df, fset)
        bt.to_csv(OUT / f"backtest_{fset}.csv", index=False)
        ok = bt.dropna(subset=["p_system"])
        m = {"n_queries": len(bt), "coverage": len(ok) / len(bt),
             "improved_rate": bt.improved.mean()}
        for name in ("p_system", "p_action_avg", "p_global", "p_no_change_similar"):
            m[name] = prob_metrics(ok.improved, ok[name])
        # predictions backed by >=5 similar cases only
        strong = ok[ok.n_support >= 5]
        m["p_system_supported>=5"] = {**prob_metrics(strong.improved, strong.p_system), "n": len(strong)}
        rel = reliability(ok.improved, ok.p_system)
        plot_reliability(rel, fset)
        m["reliability"] = rel.assign(bin=rel.bin.astype(str)).to_dict("records")
        # following the advice (observational)
        fol = bt[bt.action_taken == bt.recommended]
        nof = bt[(bt.action_taken != bt.recommended) & bt.recommended.notna()]
        m["followed_advice"] = {"n": len(fol), "improved_rate": fol.improved.mean()}
        m["did_something_else"] = {"n": len(nof), "improved_rate": nof.improved.mean()}
        hi = fol[fol.rec_level == "high"]
        m["followed_high_confidence"] = {"n": len(hi), "improved_rate": hi.improved.mean() if len(hi) else np.nan}
        m["retrieval"] = {"same_goal_diff": bt.ret_same_gd.mean(), "mean_minute_gap": bt.ret_minute_gap.mean()}
        metrics[fset] = m

        print(f"\n================ {fset.upper()} features  ({len(bt)} real 2nd-half decisions) ================")
        print(f"coverage (system had a prediction for the action taken): {m['coverage']:.0%}")
        print(f"{'predictor':28s} {'Brier (lower=better)':>22s} {'AUC (0.5=chance)':>18s} {'log loss':>10s}")
        for name, label in [("p_system", "FootballMind (retrieval)"), ("p_action_avg", "avg rate of that action"),
                            ("p_global", "global average"), ("p_no_change_similar", "no-change rate, similar")]:
            v = m[name]
            print(f"{label:28s} {v['brier']:22.4f} {v['auc']:18.3f} {v['log_loss']:10.3f}")
        s = m["p_system_supported>=5"]
        print(f"{'FootballMind, >=5 cases':28s} {s['brier']:22.4f} {s['auc']:18.3f} {s['log_loss']:10.3f}  (n={s['n']})")
        print("\ncalibration (predicted vs observed):")
        print(rel.round(3).to_string(index=False))
        print(f"\nteams that did what the system recommends: {m['followed_advice']['improved_rate']:.1%} improved "
              f"(n={m['followed_advice']['n']}) | did something else: {m['did_something_else']['improved_rate']:.1%} "
              f"(n={m['did_something_else']['n']}) | followed a HIGH-confidence advice: "
              f"{m['followed_high_confidence']['improved_rate']:.1%} (n={m['followed_high_confidence']['n']})")
        print(f"retrieval: {m['retrieval']['same_goal_diff']:.0%} of evidence has the exact same goal difference, "
              f"mean minute gap {m['retrieval']['mean_minute_gap']:.1f}")

    print("\n================ SANITY TESTS (unrealistic situations) ================")
    sanity = []
    for s, rule in SANITY:
        rec = recommend(idx, s, "cv", cases=df)
        o = rec.outlook
        passed = bool(eval(rule, {}, {"p_avoid_defeat": o.get("p_avoid_defeat", np.nan)}))
        sanity.append({"situation": s, "rule": rule, "p_avoid_defeat": o.get("p_avoid_defeat"), "n": o.get("n"), "passed": passed})
        print(f"{'PASS' if passed else 'FAIL'}  {s}  avoid-defeat {o.get('p_avoid_defeat', float('nan')):.0%} (n={o.get('n')})  rule: {rule}")
    metrics["sanity"] = sanity
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    print(f"\nsaved to {OUT}")


if __name__ == "__main__":
    main()
