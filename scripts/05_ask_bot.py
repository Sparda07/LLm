"""Command-line version of the bot (same pipeline as app.py).

Usage:
  python scripts/05_ask_bot.py                      # first struggling historical situation, full features
  python scripts/05_ask_bot.py cv <case_id>          # replay a given case with CV-style features only
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm import ask_llm, ollama_available, template_answer  # noqa: E402
from recommender import recommend  # noqa: E402
from retrieval import CaseIndex, load_cases  # noqa: E402

fset = sys.argv[1] if len(sys.argv) > 1 else "full"
df = load_cases(ROOT / "data" / "processed" / "cases.csv")
q = df[df.case_id == sys.argv[2]].iloc[0] if len(sys.argv) > 2 else df[df.struggling & ~df.is_control].iloc[0]

rec = recommend(CaseIndex(ROOT / "data" / "chroma"), q.to_dict(), fset, exclude_match=int(q["match_id"]))
print(f"SITUATION: {q['match']} | {q['team']} {q['goals_for']}-{q['goals_against']} at {q['minute']}' in {q['formation_before']}")
print(f"(really happened: {q['action_type']}, improved={q['improved']})\n")
print(rec.actions[["action_type", "n_cases", "n_improved", "success_rate", "confidence", "confidence_level"]].round(2).to_string(index=False))
print(f"no-change baseline: {rec.baseline['improved']}/{rec.baseline['n']} = {rec.baseline['rate']:.2f}\n")
try:
    answer, source = (ask_llm(rec), "LLM") if ollama_available() else (template_answer(rec), "template, Ollama not running")
except Exception as e:
    answer, source = template_answer(rec), f"template, LLM failed: {e}"
print(f"---- ANSWER ({source}) ----")
print(answer)
