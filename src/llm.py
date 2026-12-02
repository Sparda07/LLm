"""LLM layer (RAG generation) via a local Ollama server.

The LLM receives ONLY: the match situation, the statistically ranked actions with their confidence,
and the retrieved evidence cases (tagged C1, C2, ...). It must cite cases and must not invent numbers.
If Ollama is not running, `template_answer()` produces a deterministic answer from the same evidence,
so the system still works (and serves as the "no-LLM" ablation in the evaluation).
"""
from __future__ import annotations

import json
import os
import urllib.request

from recommender import Recommendation

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = os.environ.get("FOOTBALLMIND_MODEL", "qwen2.5:7b")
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
7. Always answer in English (a Bangla summary is added separately by the system when needed).
8. "Improved" means the team played better in the NEXT 15 MINUTES (outscored the opponent or raised its
   xG difference). It does NOT mean winning the match. Never say a comeback or win is likely unless the
   MATCH OUTLOOK numbers say so.
9. Always state the MATCH OUTLOOK honestly. If almost no past team in this position avoided defeat, say that
   plainly and frame the advice as improving the performance / limiting the damage, not as winning.
10. If the notes say the evidence comes from a wider band of situations, mention that the evidence is weaker.
11. The evidence cases are OTHER teams' matches. Never suggest bringing on a player by name; talk about
    positions and roles (e.g. "an extra centre forward"), not the names in the evidence.

For the FIRST answer about a situation use the format below. For FOLLOW-UP questions, answer the question
directly in 2-4 sentences, still citing cases; only name player positions exactly as written in the evidence
(e.g. "Center Forward"); if the evidence does not answer the question, say so.

Answer format (first answer):
**Match outlook:** one sentence with the comeback numbers.
**Recommendation:** one sentence.
**Why:** 2-4 bullet points citing cases.
**Confidence:** level + the numbers (supporting cases, success rate vs. no-change baseline).
**Caution:** one line on limitations of the evidence."""


def outlook_text(rec: Recommendation) -> str:
    o = rec.outlook or {}
    if not o:
        return "MATCH OUTLOOK: not available."
    gd = o["goal_diff"]
    pos = f"{abs(gd)} goal{'s' if abs(gd) != 1 else ''} {'behind' if gd < 0 else 'ahead'}" if gd else "level"
    if o.get("widened") and abs(gd) >= 3:
        pos = f"3 or more goals {'behind' if gd < 0 else 'ahead'} (no past team was exactly {abs(gd)} {'behind' if gd < 0 else 'ahead'} at this time)"
    if o["n"] == 0:
        return f"MATCH OUTLOOK: no past team in our data was {pos} at about minute {o['minute']}; no evidence."
    return (f"MATCH OUTLOOK (final results of past teams {pos} at about minute {o['minute']}): "
            f"{o['avoid_defeat']}/{o['n']} avoided defeat ({o['p_avoid_defeat']:.0%}), {o['won']}/{o['n']} won "
            f"({o['p_win']:.0%}), {o['reduced_gap']}/{o['n']} improved the score difference by full time.")


def build_context(rec: Recommendation) -> str:
    s = rec.state
    lines = [
        "SITUATION",
        f"- Minute {s['minute']}, score {s['goals_for']}-{s['goals_against']} ({s['game_state']}), "
        f"formation {s.get('formation_before') or 'unknown'}, opponent {s.get('opp_formation') or 'unknown'}.",
    ]
    if s.get("problem"):
        lines.append(f"- Coach's description: \"{s['problem']}\"")
    if s.get("coach_answers"):
        lines.append(f"- Coach's answers about the last 15 minutes: {s['coach_answers']}")
    shape = {k: s.get(k) for k in ("all_width", "all_depth", "all_compactness", "all_line_height") if s.get(k) is not None}
    if shape:
        lines.append("- Team shape from video: " + ", ".join(f"{k[4:]}={v:.1f}" for k, v in shape.items()))
    lines += ["", outlook_text(rec)]
    for n in rec.notes:
        lines.append(f"NOTE: {n}")
    b = rec.baseline
    has_model = "model_p" in rec.actions
    lines += ["", f"BASELINE (similar situations where the team changed nothing): "
                  f"{b['improved']}/{b['n']} improved, rate {b['rate']:.2f}"
                  + (f"; MODEL estimate if nothing changes: {b['model_p']:.0%}" if "model_p" in b else ""),
              "", "RANKED ACTIONS (MODEL = probability from the trained model; EVIDENCE = similar past cases)"
              if has_model else "RANKED ACTIONS (computed statistically)"]
    for _, a in rec.actions.iterrows():
        model_txt = (f"MODEL: {a['model_p']:.0%} chance to improve ({a['model_uplift'] * 100:+.0f} points vs no change); "
                     if has_model else "")
        lines.append(
            f"- {a['action_text']} [{a['action_type']}]: {model_txt}"
            f"EVIDENCE: {a['n_improved']}/{a['n_cases']} similar cases improved "
            f"(rate {a['success_rate']:.2f}, 90% interval {a['ci90_low']:.2f}-{a['ci90_high']:.2f}) "
            f"-> confidence {a['confidence_level']}"
            + (f"; typical new formation {a['typical_new_formation']}" if isinstance(a.get("typical_new_formation"), str) else ""))
    lines += ["", f"EVIDENCE CASES (the {PER_ACTION} most similar per action)"]
    for _, e in evidence_list(rec).iterrows():
        lines.append(f"[{e['tag']}] ({e['action_type']}) {e['evidence']}")
    return "\n".join(lines)


def ask_llm(rec: Recommendation, question: str = "What should we change now?",
            model: str = DEFAULT_MODEL, history: list | None = None, timeout: int = 400,
            on_text=None) -> str:
    """history = earlier turns about this same situation ([{"role", "content"}, ...]).
    The evidence context always comes first, then the conversation, then the new question.
    on_text: optional callback(text_so_far): the answer is streamed token by token, so the coach sees
    the first words after ~1-2 s instead of waiting for the whole answer."""
    if history:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_context(rec)},
                    *history,
                    {"role": "user", "content":
                        "FOLLOW-UP QUESTION. Answer it directly in 2-4 sentences. Do NOT repeat the "
                        "Recommendation/Why/Confidence format. Cite the evidence cases you use as [C#]. If the "
                        f"evidence does not answer it, say so.\n\nQuestion: {question}"}]
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_context(rec) + f"\n\nCOACH'S QUESTION: {question}"}]
    body = json.dumps({"model": model, "messages": messages, "stream": on_text is not None,
                       # keep the model in memory between questions (default unloads after 5 min -> slow first answer)
                       "keep_alive": "60m",
                       # 4096-token context fits the evidence bundle; cap the answer length for speed
                       # temperature 0: same evidence -> same answer (consistency); seed fixed as well
                       # repeat_penalty: greedy decoding of a 7B model can loop on one word
                       "options": {"temperature": 0, "seed": 42, "repeat_penalty": 1.15,
                                   "num_ctx": 4096, "num_predict": 350}}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if on_text is None:
                return json.loads(r.read())["message"]["content"]
            text = ""
            for line in r:                         # Ollama streams one JSON object per line
                if not line.strip():
                    continue
                chunk = json.loads(line)
                text += chunk.get("message", {}).get("content", "")
                on_text(text)
                if chunk.get("done"):
                    break
            return text
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError(f"Ollama is running but model '{model}' is not downloaded. "
                               f"Run: ollama pull {model}") from e
        raise


BN_ACTION = {
    "shape_change_attacking": "ফরমেশন বদলে দলকে আরও আক্রমণাত্মক করুন",
    "shape_change_defensive": "ফরমেশন বদলে দলকে আরও রক্ষণাত্মক / নিয়ন্ত্রিত করুন",
    "shape_change_neutral": "একই ভারসাম্য রেখে ফরমেশন নতুনভাবে সাজান",
    "subs_only_attacking": "আক্রমণাত্মক বদলি করুন (যেমন মিডফিল্ডারের বদলে ফরোয়ার্ড)",
    "subs_only_defensive": "রক্ষণাত্মক বদলি করুন",
    "subs_only_neutral": "একই পজিশনে বদলি করুন (নতুন শক্তি, একই কাঠামো)",
}
BN_LEVEL = {"high": "উচ্চ", "medium": "মাঝারি", "low": "নিম্ন", "insufficient evidence": "পর্যাপ্ত প্রমাণ নেই"}


def bangla_summary(rec: Recommendation) -> str:
    """Deterministic Bangla summary (the 7B model writes unreliable Bangla: wrong meanings, invented details).
    Every number comes straight from the statistics, so it cannot be mistranslated."""
    o, b, best = rec.outlook or {}, rec.baseline, rec.best
    lines = []
    if o.get("n"):
        lines.append(f"**ম্যাচের বাস্তবতা:** অতীতে প্রায় এই মিনিটে একই গোল-ব্যবধানে থাকা {o['n']}টি দলের মধ্যে "
                     f"{o['avoid_defeat']}টি হার এড়িয়েছে ({o['p_avoid_defeat']:.0%}) এবং {o['won']}টি জিতেছে ({o['p_win']:.0%}).")
    if best is None:
        lines.append("**পরামর্শ:** কোনো পরিবর্তনের পক্ষে যথেষ্ট প্রমাণ নেই (প্রতিটির জন্য অন্তত ৫টি অতীত উদাহরণ দরকার).")
        lines.append(f"**তুলনা:** কিছু না বদলানো দলগুলোর {b['rate']:.0%} পরের ১৫ মিনিটে ভালো খেলেছে.")
        return "\n\n".join(lines)
    tf = best.get("typical_new_formation")
    form = f" (সাধারণত {tf} ফরমেশনে)" if isinstance(tf, str) else ""
    ev = evidence_list(rec)
    tags = " ".join(f"[{t}]" for t in ev[ev["action_type"] == best["action_type"]]["tag"])
    model_line = (f"**মডেলের হিসাব:** এই পরিবর্তনে পরের ১৫ মিনিটে খেলা ভালো হওয়ার সম্ভাবনা {best['model_p']:.0%}, "
                  f"কিছু না বদলালে {b['model_p']:.0%} ({best['model_uplift'] * 100:+.0f} পয়েন্ট)."
                  if "model_p" in best and "model_p" in b else None)
    lines += [f"**পরামর্শ:** {BN_ACTION.get(best['action_type'], best['action_type'])}{form}."]
    if model_line:
        lines.append(model_line)
    lines += [
        f"**প্রমাণ:** একই রকম {best['n_cases']}টি অতীত পরিস্থিতির {best['n_improved']}টিতে এই পরিবর্তনের পর "
        f"পরের ১৫ মিনিটে দলের খেলা ভালো হয়েছিল (ম্যাচের ফল নয়); কিছু না বদলালে এই হার ছিল {b['rate']:.0%}. {tags}",
        f"**আস্থা:** {BN_LEVEL.get(best['confidence_level'], best['confidence_level'])}.",
    ]
    return "\n\n".join(lines)


def ensure_citations(answer: str, rec: Recommendation) -> str:
    """If the LLM forgot to cite, append the evidence for the recommended change ([C#] tags).
    Deterministic post-check, so every first answer is traceable to past cases."""
    import re
    if re.search(r"C\d+", answer) or rec.best is None:
        return answer
    ev = evidence_list(rec)
    best = ev[ev["action_type"] == rec.best["action_type"]]
    if not len(best):
        return answer
    tags = " ".join(f"[{t}]" for t in best["tag"])
    return answer.rstrip() + f"\n\n**Evidence:** {tags} (past cases of this change; open 'Evidence' below)"


def ollama_available() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False


def template_answer(rec: Recommendation) -> str:
    """Deterministic answer from the same evidence (fallback + no-LLM ablation)."""
    best, b = rec.best, rec.baseline
    outlook = "**Match outlook:** " + outlook_text(rec).split(": ", 1)[-1] + "\n\n"
    if best is None:
        return (outlook + "**Recommendation:** no change is clearly supported.\n\n"
                f"**Why:** none of the possible changes has enough similar historical cases (≥5). "
                f"In similar situations, teams that changed nothing improved {b['rate']:.0%} of the time.\n\n"
                "**Confidence:** insufficient evidence.")
    ev = evidence_list(rec)
    tags = [f"[{r['tag']}]" for _, r in ev.iterrows()
            if r["action_type"] == best["action_type"] and bool(r["improved"])]
    tf = best.get("typical_new_formation")
    form = f" (most often to {tf})" if isinstance(tf, str) else ""
    model_txt = (f"The model estimates a {best['model_p']:.0%} chance of a better next 15 minutes with this change, "
                 f"vs {b['model_p']:.0%} with no change ({best['model_uplift'] * 100:+.0f} points). "
                 if "model_p" in best and "model_p" in b else "")
    return (outlook + f"**Recommendation:** {best['action_text']}{form}.\n\n"
            f"**Why:** {model_txt}In {best['n_improved']} of {best['n_cases']} similar past situations this improved the "
            f"team's performance in the next 15 minutes (not the final result) {' '.join(tags)}; "
            f"teams that changed nothing improved {b['rate']:.0%} of the time.\n\n"
            f"**Confidence:** {best['confidence_level']} — evidence rate {best['success_rate']:.2f} "
            f"(90% interval {best['ci90_low']:.2f}–{best['ci90_high']:.2f}).\n\n"
            "**Caution:** based on observed outcomes after similar changes, not proof that the change caused them.")
