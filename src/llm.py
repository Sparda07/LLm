"""LLM layer (RAG generation) via a local Ollama server.

The LLM receives ONLY: the match situation, the statistically ranked actions with their confidence,
and the retrieved evidence cases (tagged C1, C2, ...). It must cite cases and must not invent numbers.
If Ollama is not running, `template_answer()` produces a deterministic answer from the same evidence,
so the system still works (and serves as the "no-LLM" ablation in the evaluation).
"""
from __future__ import annotations

import json
import urllib.request

from recommender import Recommendation

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:7b"
PER_ACTION = 3   # evidence cases shown per action type


def evidence_list(rec: Recommendation):
    """The cases shown to the LLM / coach, tagged C1..Cn: the PER_ACTION nearest cases of each
    action type, in the order the actions are ranked. Every recommended action therefore has
    citable evidence (both successes and failures)."""
    import pandas as pd
    if not len(rec.evidence) or not len(rec.actions):
        return rec.evidence.head(0)
    parts = [rec.evidence[rec.evidence["action_type"] == a].sort_values("distance").head(PER_ACTION)
             for a in rec.actions["action_type"]]
    ev = pd.concat(parts, ignore_index=True)
    ev["tag"] = [f"C{j}" for j in range(1, len(ev) + 1)]
    return ev

SYSTEM_PROMPT = """You are FootballMind, a tactical assistant for football coaches during a live match.
You do NOT invent tactics. You explain recommendations that come from retrieved historical cases.

Rules:
1. Use ONLY the situation, the ranked actions and the evidence cases given to you.
2. Every factual claim about past matches must cite the case tag, e.g. [C2].
3. Report the confidence level and numbers exactly as given. Never make up percentages.
4. If the top action has "insufficient evidence" or "low" confidence, say so clearly.
5. Remember that changing nothing also has a success rate (the baseline); compare against it.
6. Be short and practical: a coach has seconds to read this.

Answer format:
**Recommendation:** one sentence.
**Why:** 2-4 bullet points citing cases.
**Confidence:** level + the numbers (supporting cases, success rate vs. no-change baseline).
**Caution:** one line on limitations of the evidence."""


def build_context(rec: Recommendation) -> str:
    s = rec.state
    lines = [
        "SITUATION",
        f"- Minute {s['minute']}, score {s['goals_for']}-{s['goals_against']} ({s['game_state']}), "
        f"formation {s.get('formation_before', 'unknown')}, opponent {s.get('opp_formation', 'unknown')}.",
    ]
    shape = {k: s.get(k) for k in ("all_width", "all_depth", "all_compactness", "all_line_height") if s.get(k) is not None}
    if shape:
        lines.append("- Team shape from video: " + ", ".join(f"{k[4:]}={v:.1f}" for k, v in shape.items()))
    b = rec.baseline
    lines += ["", f"BASELINE (similar situations where the team changed nothing): "
                  f"{b['improved']}/{b['n']} improved, rate {b['rate']:.2f}", "", "RANKED ACTIONS (computed statistically)"]
    for _, a in rec.actions.iterrows():
        lines.append(
            f"- {a['action_text']} [{a['action_type']}]: {a['n_improved']}/{a['n_cases']} similar cases improved, "
            f"success {a['success_rate']:.2f} (90% interval {a['ci90_low']:.2f}-{a['ci90_high']:.2f}), "
            f"P(better than no change)={a['confidence']:.2f} -> confidence {a['confidence_level']}"
            + (f"; typical new formation {a['typical_new_formation']}" if a.get("typical_new_formation") else ""))
    lines += ["", f"EVIDENCE CASES (the {PER_ACTION} most similar per action)"]
    for _, e in evidence_list(rec).iterrows():
        lines.append(f"[{e['tag']}] ({e['action_type']}) {e['evidence']}")
    return "\n".join(lines)


def ask_llm(rec: Recommendation, question: str = "What should we change now?",
            model: str = DEFAULT_MODEL, history: list | None = None, timeout: int = 400) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_context(rec) + f"\n\nCOACH'S QUESTION: {question}"}]
    messages += history or []
    body = json.dumps({"model": model, "messages": messages, "stream": False,
                       # 4096-token context fits the evidence bundle; cap the answer length for speed
                       "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 350}}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["message"]["content"]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError(f"Ollama is running but model '{model}' is not downloaded. "
                               f"Run: ollama pull {model}") from e
        raise


def ollama_available() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False


def template_answer(rec: Recommendation) -> str:
    """Deterministic answer from the same evidence (fallback + no-LLM ablation)."""
    best, b = rec.best, rec.baseline
    if best is None:
        return ("**Recommendation:** no change is clearly supported.\n\n"
                f"**Why:** none of the possible changes has enough similar historical cases (≥5). "
                f"In similar situations, teams that changed nothing improved {b['rate']:.0%} of the time.\n\n"
                "**Confidence:** insufficient evidence.")
    ev = evidence_list(rec)
    tags = [f"[{r['tag']}]" for _, r in ev.iterrows()
            if r["action_type"] == best["action_type"] and bool(r["improved"])]
    form = f" (most often to {best['typical_new_formation']})" if best.get("typical_new_formation") else ""
    return (f"**Recommendation:** {best['action_text']}{form}.\n\n"
            f"**Why:** in {best['n_improved']} of {best['n_cases']} similar past situations this improved the team's "
            f"next 15 minutes {' '.join(tags)}; teams that changed nothing improved {b['rate']:.0%} of the time.\n\n"
            f"**Confidence:** {best['confidence_level']} — P(better than no change) = {best['confidence']:.2f}, "
            f"success {best['success_rate']:.2f} (90% interval {best['ci90_low']:.2f}–{best['ci90_high']:.2f}).\n\n"
            "**Caution:** based on observed outcomes after similar changes, not proof that the change caused them.")
