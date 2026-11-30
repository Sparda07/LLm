"""Demo: take one real struggling situation, hide its match from the index (leave-one-match-out),
retrieve similar cases and rank possible actions with evidence-based confidence.

Usage:  python scripts/04_demo_query.py [full|cv] [case_id]
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from confidence import rank_actions  # noqa: E402
from retrieval import CaseIndex, load_cases  # noqa: E402

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 200)
df = load_cases(ROOT / "data" / "processed" / "cases.csv")
idx = CaseIndex(ROOT / "data" / "chroma")

fset = sys.argv[1] if len(sys.argv) > 1 else "full"
case_id = sys.argv[2] if len(sys.argv) > 2 else None
q = df[df.case_id == case_id].iloc[0] if case_id else df[(df.struggling) & (~df.is_control)].iloc[0]
state = q.to_dict()

print(f"QUERY [{fset}]: {q['match']} | {q['team']} {q['game_state']} {q['goals_for']}-{q['goals_against']}, "
      f"minute {q['minute']}, formation {q['formation_before']}")
print(f"  (what really happened: {q['action_type']}, improved={q['improved']})\n")

iv = idx.search(state, fset, k=30, controls=False, exclude_match=q["match_id"])
ctrl = idx.search(state, fset, k=30, controls=True, exclude_match=q["match_id"])
print(f"retrieved {len(iv)} intervention cases, {len(ctrl)} no-change cases")
print("nearest 3 pieces of evidence:")
for e in iv.head(3)["evidence"]:
    print("  -", e)

ranked, base = rank_actions(iv, ctrl)
print(f"\nbaseline (no change, similar situations): {base['improved']}/{base['n']} improved -> {base['rate']:.2f}")
print(ranked[["action_type", "n_cases", "n_improved", "success_rate", "ci90_low", "ci90_high",
              "uplift_vs_no_change", "confidence", "confidence_level", "typical_new_formation"]].round(2).to_string())
