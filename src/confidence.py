"""Evidence-based confidence for tactical recommendations.

Confidence is computed from the retrieved cases with statistics, NOT asked from the LLM.

For each action type among the k most similar INTERVENTION cases:
    success rate  p_a ~ Beta(1 + successes, 1 + failures)
For the k most similar NO-CHANGE (control) cases:
    baseline      p_0 ~ Beta(1 + successes, 1 + failures)

confidence = P(p_a > p_0): the probability that this action does better than changing nothing,
estimated by Monte-Carlo sampling of the two Beta posteriors. This matters because struggling teams
often improve anyway (regression to the mean), so a raw success rate alone would overstate the evidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_CASES = 5           # fewer supporting cases than this -> "insufficient evidence"
N_SAMPLES = 20000
rng = np.random.default_rng(0)


def beta_posterior(successes: int, n: int) -> tuple[float, float]:
    return 1 + successes, 1 + n - successes


def level(conf: float, n: int) -> str:
    if n < MIN_CASES:
        return "insufficient evidence"
    if conf >= 0.8:
        return "high"
    if conf >= 0.6:
        return "medium"
    return "low"


def rank_actions(iv: pd.DataFrame, ctrl: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """iv: retrieved intervention cases; ctrl: retrieved control cases (both from CaseIndex.search)."""
    s0, n0 = int(ctrl["improved"].sum()) if len(ctrl) else 0, len(ctrl)
    a0, b0 = beta_posterior(s0, n0)
    p0_samples = rng.beta(a0, b0, N_SAMPLES)
    baseline = {"n": n0, "improved": s0, "rate": (s0 + 1) / (n0 + 2)}

    rows = []
    for action, g in iv.groupby("action_type"):
        s, n = int(g["improved"].sum()), len(g)
        a, b = beta_posterior(s, n)
        pa_samples = rng.beta(a, b, N_SAMPLES)
        conf = float((pa_samples > p0_samples).mean())
        good = g[g["improved"].astype(bool)]
        changed = good[good["formation_before"] != good["formation_after"]]
        rows.append({
            "action_type": action, "n_cases": n, "n_improved": s,
            "success_rate": (s + 1) / (n + 2),
            "ci90_low": float(np.quantile(pa_samples, 0.05)), "ci90_high": float(np.quantile(pa_samples, 0.95)),
            "uplift_vs_no_change": (s + 1) / (n + 2) - baseline["rate"],
            "confidence": conf, "confidence_level": level(conf, n),
            "mean_similarity_distance": float(g["distance"].mean()),
            # concrete suggestion: most common target formation among successful cases of this type
            "typical_new_formation": changed["formation_after"].mode().iloc[0] if len(changed) else None,
            "example_case_ids": good.sort_values("distance")["case_id"].head(3).tolist(),
        })
    ranked = pd.DataFrame(rows)
    if len(ranked):
        ranked = ranked.sort_values(["confidence", "n_cases"], ascending=False).reset_index(drop=True)
    return ranked, baseline
