"""Chat front-end logic: understand the coach's free-text message and keep the match situation.

The coach writes naturally (English or Bangla), e.g.
    "65 min, we're losing 0-1, playing 4-3-3 against their 5-3-2, we can't create chances"
We extract minute / score / formations with fast rules first; only if something essential is
missing do we ask the LLM to extract it. The situation is remembered across messages, so the
coach can just say "now it's 75 minutes" later.

The live video (CV) side is configured in the backend (data/cv/live_match.json), never in the UI.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
FORMATION_RE = re.compile(r"\b([3-5](?:\s*-\s*[1-6]){2,3})\b")
MINUTE_RES = [
    re.compile(r"(\d{1,3})\s*(?:'|’|′|\s*(?:th|st|nd|rd)?\s*(?:min\b|mins\b|minute|minutes|মিনিট))", re.I),
    re.compile(r"(?:minute|min|মিনিট)\s*(\d{1,3})", re.I),
]
SCORE_RE = re.compile(r"\b(\d{1,2})\s*[-–:]\s*(\d{1,2})\b")
LOSING_WORDS = ("losing", "behind", "down", "trailing", "পিছিয়ে", "হারছি", "হারতেছি")
WINNING_WORDS = ("winning", "ahead", "leading", "up by", "এগিয়ে", "জিতছি")
DRAW_WORDS = ("draw", "drawing", "level", "tied", "ড্র", "সমতা")
ESSENTIAL = ("minute", "goals_for", "goals_against")

# ------------------------------------------------------------------ safety / scope guard
HARMFUL = ("injure", "injury on purpose", "hurt", "break his leg", "break their", "take him out", "kick him",
           "bribe", "fix the match", "match-fixing", "match fixing", "betting", "bet on", "odds", "dope", "doping",
           "steroid", "drug", "racist", "abuse the referee", "fake an injury", "fake injury", "dive to",
           "আঘাত কর", "ইনজুরি করাতে", "ঘুষ", "বাজি", "পাতানো", "ডোপ")
FOOTBALL = ("formation", "press", "sub", "striker", "forward", "midfield", "defend", "defence", "defense", "attack",
            "goal", "minute", "score", "winger", "wing", "player", "team", "tactic", "match", "chance", "shape",
            "losing", "winning", "draw", "ball", "possession", "counter", "cross", "ফরমেশন", "গোল", "মিনিট", "খেল",
            "আক্রমণ", "রক্ষণ", "বদলি", "ম্যাচ", "পিছিয়ে", "এগিয়ে")
REFUSAL_HARMFUL = {
    "en": ("I can't help with that. FootballMind only gives fair, legal tactical advice based on past matches "
           "(no injuring players, cheating, match-fixing or betting)."),
    "bn": ("এতে সাহায্য করতে পারব না। FootballMind শুধু অতীতের ম্যাচের ভিত্তিতে ন্যায্য ও বৈধ ট্যাকটিক্যাল পরামর্শ দেয় "
           "(খেলোয়াড়কে আঘাত, প্রতারণা, ম্যাচ পাতানো বা বাজি নয়)।"),
}
REFUSAL_OFF_TOPIC = {
    "en": "I can only help with in-match football tactics. Tell me the minute, the score, your formation and what is going wrong.",
    "bn": "আমি শুধু ম্যাচ চলাকালীন ফুটবল ট্যাকটিক্স নিয়ে সাহায্য করতে পারি। মিনিট, স্কোর, ফরমেশন আর কী সমস্যা হচ্ছে লিখুন।",
}
BN_RE = re.compile(r"[ঀ-৿]")


def language(text: str) -> str:
    """'bn' if the coach wrote Bangla, else 'en'."""
    return "bn" if BN_RE.search(text or "") else "en"


def guard(text: str, has_situation: bool) -> str | None:
    """Return a refusal message (in the coach's language) if the request is harmful or off-topic, else None."""
    low, lang = text.lower(), language(text)
    if any(w in low for w in HARMFUL):
        return REFUSAL_HARMFUL[lang]
    if not has_situation and not _rule_parse(text) and not any(w in low for w in FOOTBALL):
        return REFUSAL_OFF_TOPIC[lang]
    return None


def _rule_parse(text: str) -> dict:
    t = text.translate(BN_DIGITS)
    out = {}
    forms = [re.sub(r"\s+", "", f) for f in FORMATION_RE.findall(t)]
    if forms:
        out["formation_before"] = forms[0]
        if len(forms) > 1:
            out["opp_formation"] = forms[1]
    t_wo = FORMATION_RE.sub(" ", t)                      # so "4-3-3" is not read as a score
    for rx in MINUTE_RES:
        m = rx.search(t_wo)
        if m and 0 < int(m.group(1)) <= 130:
            out["minute"] = int(m.group(1))
            break
    m = SCORE_RE.search(t_wo)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        low = t.lower()
        if any(w in low for w in LOSING_WORDS) and a > b or any(w in low for w in WINNING_WORDS) and a < b:
            a, b = b, a                                   # "losing 1-0" -> we have 0, they have 1
        out["goals_for"], out["goals_against"] = a, b
    elif any(w in t.lower() for w in DRAW_WORDS) and re.search(r"\b0\b|goalless|গোলশূন্য", t.lower()):
        out["goals_for"] = out["goals_against"] = 0
    return out


def _llm_parse(text: str, model: str, url: str = "http://localhost:11434/api/chat") -> dict:
    prompt = ("Extract the football match situation from the coach's message. Reply with JSON only: "
              '{"minute": int|null, "goals_for": int|null, "goals_against": int|null, '
              '"formation_before": "e.g. 4-3-3"|null, "opp_formation": string|null}. '
              "goals_for = the coach's team. Use null when not stated.\n\nMessage: " + text)
    body = json.dumps({"model": model, "stream": False, "format": "json",
                       "messages": [{"role": "user", "content": prompt}],
                       "options": {"temperature": 0, "num_predict": 80}}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = json.loads(json.loads(r.read())["message"]["content"])
    out = {}
    for k in ("minute", "goals_for", "goals_against"):
        if isinstance(raw.get(k), (int, float)):
            out[k] = int(raw[k])
    for k in ("formation_before", "opp_formation"):
        if isinstance(raw.get(k), str) and FORMATION_RE.fullmatch(raw[k].strip()):
            out[k] = re.sub(r"\s+", "", raw[k])
    return out


def parse_message(text: str, use_llm: bool, model: str) -> dict:
    """Situation fields found in this message (only the ones it mentions)."""
    found = _rule_parse(text)
    if use_llm and not all(k in found for k in ESSENTIAL):
        try:
            for k, v in _llm_parse(text, model).items():
                found.setdefault(k, v)
        except Exception:
            pass
    return found


def missing_fields(situation: dict) -> list[str]:
    return [k for k in ESSENTIAL if situation.get(k) is None]


def ask_for_missing(missing: list[str], lang: str = "en") -> str:
    need = []
    if lang == "bn":
        if "minute" in missing:
            need.append("**মিনিট** (যেমন ৬৫)")
        if "goals_for" in missing or "goals_against" in missing:
            need.append("আপনাদের দিক থেকে **স্কোর** (যেমন ০-১)")
        return ("অতীতের ম্যাচের সাথে তুলনা করতে আমার দরকার " + " আর ".join(need) +
                "। ফরমেশন আর কী সমস্যা হচ্ছে বললে আরও ভালো হয় (যেমন *\"৬৫ মিনিট, ০-১, ৪-৩-৩, সুযোগ হচ্ছে না\"*)।")
    if "minute" in missing:
        need.append("the **minute** (e.g. 65')")
    if "goals_for" in missing or "goals_against" in missing:
        need.append("the **score** from your side (e.g. 0-1)")
    return ("To compare with past matches I need " + " and ".join(need) +
            ". Your formation and what is going wrong help too (e.g. *\"65', 0-1, we play 4-3-3, no chances\"*).")


# ------------------------------------------------------------------ live video (backend config)
def live_video_features(cv_dir: Path) -> tuple[dict, str | None]:
    """Team shape of OUR team from the live video analysis, if configured.

    data/cv/live_match.json = {"clip": "SNGS-021", "our_side": "L"}  (L = defends the left end).
    Without that file there is no live video: the system uses minute + score over all matches
    (a random processed clip is not the coach's match, so it must not be used silently)."""
    cfg_file = cv_dir / "live_match.json"
    feats_dir = cv_dir / "features"
    if not cfg_file.exists():
        return {}, None
    cfg = json.loads(cfg_file.read_text())
    f = feats_dir / f"{cfg.get('clip')}.json"
    if not f.exists():
        return {}, None
    teams = json.loads(f.read_text()).get("teams", {})
    side = cfg.get("our_side", "L")
    t = teams.get(side) or {}
    if (t.get("n_frames") or 0) < 5:      # too little usable video in this clip
        return {}, None
    shape = {f"all_{k}": t[k] for k in ("width", "depth", "centroid_x", "compactness", "line_height") if t.get(k) is not None}
    return shape, f.stem
