"""Quick multiple-choice questions the assistant asks the coach about the last 15 minutes.

Why: with only minute + score the system cannot tell which change works (backtest AUC 0.50); with
the in-game statistics it can (AUC 0.65). A coach does not know xG numbers, but can answer
"who has more of the ball?" in one click. Each answer is mapped to the real distribution of that
statistic in the case base:
    low  -> 17th percentile, mid -> 50th, high -> 83rd   (medians of the bottom / middle / top third)
"Don't know" leaves the statistic OUT of the similarity search (never filled with an average).

The same quantisation is used in the backtest to simulate a coach's answers from the true numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL_PCT = {"low": 17, "mid": 50, "high": 83}     # representative value of each third
CUT_PCT = (33.3, 66.7)                              # thirds used to simulate answers in the backtest
SKIP = "skip"

# key, statistics it sets, (option level, English label, Bangla label)...
QUESTIONS = [
    {"key": "possession", "features": ["pre_possession"],
     "en": "Who has had more of the ball in the last 15 minutes?",
     "bn": "গত ১৫ মিনিটে বল কার দখলে বেশি ছিল?",
     "options": [("high", "We have more", "আমাদের বেশি"), ("mid", "About equal", "প্রায় সমান"),
                 ("low", "They have more", "ওদের বেশি")]},
    {"key": "our_chances", "features": ["pre_xg_for", "pre_shots_for"],
     "en": "How many goal chances are WE creating?",
     "bn": "আমরা কতটা গোলের সুযোগ তৈরি করছি?",
     "options": [("high", "Many", "অনেক"), ("mid", "Some", "কিছু"), ("low", "Almost none", "প্রায় কিছুই না")]},
    {"key": "their_chances", "features": ["pre_xg_against", "pre_shots_against"],
     "en": "How many chances are THEY creating against us?",
     "bn": "ওরা আমাদের বিরুদ্ধে কতটা সুযোগ তৈরি করছে?",
     "options": [("high", "Many", "অনেক"), ("mid", "Some", "কিছু"), ("low", "Almost none", "প্রায় কিছুই না")]},
    {"key": "territory", "features": ["pre_field_tilt"],
     "en": "Where is most of the play happening?",
     "bn": "খেলা বেশিরভাগ মাঠের কোন অংশে হচ্ছে?",
     "options": [("high", "In their half", "ওদের অর্ধে"), ("mid", "Midfield", "মাঝমাঠে"),
                 ("low", "In our half", "আমাদের অর্ধে")]},
    # PPDA: LOWER = more pressing, so "high press" maps to the LOW end of the statistic
    {"key": "pressing", "features": ["pre_ppda_log"],
     "en": "How high are WE pressing?",
     "bn": "আমরা কতটা উঁচুতে প্রেস করছি?",
     "options": [("low", "High press", "উঁচু প্রেস"), ("mid", "Medium", "মাঝারি"),
                 ("high", "Sitting deep", "নিচে বসে আছি")]},
    # momentum: territory in the last 5 minutes only (who is on top RIGHT NOW)
    {"key": "momentum", "features": ["m5_field_tilt"],
     "en": "Who has been on top in the LAST 5 minutes?",
     "bn": "শেষ ৫ মিনিটে কারা চাপ দিচ্ছে?",
     "options": [("high", "We are", "আমরা"), ("mid", "Even", "সমান সমান"), ("low", "They are", "ওরা")]},
]
MCQ_FEATURES = [f for q in QUESTIONS for f in q["features"]]

# questions whose answer IS the value (no percentile mapping): strong signals a coach knows instantly
DIRECT_QUESTIONS = [
    {"key": "red_cards", "feature": "man_diff",
     "en": "Any red cards?", "bn": "কোনো লাল কার্ড হয়েছে?",
     "options": [(-1, "We are a player down", "আমরা একজন কম"), (0, "No red cards", "কোনো লাল কার্ড নেই"),
                 (1, "They are a player down", "ওরা একজন কম")]},
    {"key": "venue", "feature": "is_home",
     "en": "Where are you playing?", "bn": "কোথায় খেলছেন?",
     "options": [(1, "Home", "নিজেদের মাঠে"), (0, "Away", "প্রতিপক্ষের মাঠে")]},
    # 'extra': optional details, shown folded in the app
    {"key": "yellows", "feature": "yellows_for", "clip": (0, 2), "extra": True,
     "en": "How many of OUR players are on a yellow card?", "bn": "আমাদের কয়জন খেলোয়াড় হলুদ কার্ড পেয়েছে?",
     "options": [(0, "None", "কেউ না"), (1, "One", "একজন"), (2, "Two or more", "দুই বা বেশি")]},
    {"key": "last_goal", "feature": "last_goal", "extra": True,
     "en": "Who scored the last goal?", "bn": "শেষ গোলটা কে করেছে?",
     "options": [(1, "We did", "আমরা"), (-1, "They did", "ওরা"), (0, "No goals yet", "এখনো গোল হয়নি")]},
    {"key": "lost_lead", "feature": "lost_lead", "clip": (0, 1), "extra": True,
     "en": "Were you leading earlier and lost the lead?", "bn": "আগে এগিয়ে ছিলেন, পরে লিড হারিয়েছেন?",
     "options": [(1, "Yes", "হ্যাঁ"), (0, "No", "না")]},
    {"key": "opp_back", "feature": "opp_back", "clip": (3, 4), "extra": True,
     "en": "How many defenders does the opponent play at the back?", "bn": "প্রতিপক্ষ পেছনে কয়জন ডিফেন্ডার খেলাচ্ছে?",
     "options": [(4, "Back four", "চারজন"), (3, "Back three / five", "তিনজন / পাঁচজন")]},
    {"key": "knockout", "feature": "is_knockout", "clip": (0, 1), "extra": True,
     "en": "Is this a knockout match?", "bn": "এটা কি নকআউট ম্যাচ?",
     "options": [(1, "Yes, knockout", "হ্যাঁ, নকআউট"), (0, "No, league / group", "না, লিগ / গ্রুপ")]},
]
SKIP_LABEL = {"en": "Don't know", "bn": "জানি না"}
FORMATION_Q = {"key": "formation", "en": "What is your current formation?", "bn": "আপনাদের এখনকার ফরমেশন কী?"}
FORMATIONS = ["4-3-3", "4-2-3-1", "4-4-2", "3-5-2", "4-1-4-1", "3-4-3"]
UI = {
    "en": {"intro": "To give a better recommendation, a few quick questions about the **last 15 minutes** "
                    "(pick *Don't know* to skip any):",
           "submit": "Get recommendation", "skip_all": "Skip questions", "more": "More match details (optional)"},
    "bn": {"intro": "আরও ভালো পরামর্শের জন্য **গত ১৫ মিনিট** নিয়ে কয়েকটা দ্রুত প্রশ্ন "
                    "(যেকোনোটা বাদ দিতে *জানি না* বাছুন):",
           "submit": "পরামর্শ দাও", "skip_all": "প্রশ্ন বাদ দাও", "more": "ম্যাচের আরও তথ্য (ঐচ্ছিক)"},
}


class MCQ:
    def __init__(self, cases: pd.DataFrame):
        iv = cases[~cases["is_control"]]
        self.level_value = {f: {lvl: float(np.nanpercentile(iv[f], p)) for lvl, p in LEVEL_PCT.items()}
                            for f in MCQ_FEATURES}
        self.cuts = {f: [float(np.nanpercentile(iv[f], p)) for p in CUT_PCT] for f in MCQ_FEATURES}

    # ---------------------------------------------------------------- live use
    @staticmethod
    def questions(lang: str, need_formation: bool) -> list[dict]:
        out = []
        for q in QUESTIONS + DIRECT_QUESTIONS:
            opts = [(lvl, en if lang == "en" else bn) for lvl, en, bn in q["options"]] + [(SKIP, SKIP_LABEL[lang])]
            out.append({"key": q["key"], "text": q[lang], "options": opts, "extra": q.get("extra", False)})
        if need_formation:
            out.append({"key": "formation", "text": FORMATION_Q[lang],
                        "options": [(f, f) for f in FORMATIONS] + [(SKIP, SKIP_LABEL[lang])]})
        return out

    def answers_to_state(self, answers: dict) -> dict:
        """{'possession': 'high', 'our_chances': 'skip', ...} -> {feature: value} (skipped -> absent)."""
        state = {}
        for q in QUESTIONS:
            lvl = answers.get(q["key"], SKIP)
            if lvl in LEVEL_PCT:
                for f in q["features"]:
                    state[f] = self.level_value[f][lvl]
        for q in DIRECT_QUESTIONS:
            v = answers.get(q["key"], SKIP)
            if v != SKIP and v is not None:
                state[q["feature"]] = float(v)
                if q["key"] == "last_goal" and v == 0:     # no goals yet -> a lead cannot have been lost
                    state.setdefault("lost_lead", 0.0)
        return state

    @staticmethod
    def describe(answers: dict) -> str:
        """English text of the coach's answers, for the LLM context."""
        parts = []
        for q in QUESTIONS + DIRECT_QUESTIONS:
            lvl = answers.get(q["key"], SKIP)
            label = next((en for l, en, _ in q["options"] if l == lvl), None)
            if label:
                parts.append(f"{q['en']} -> {label}")
        return "; ".join(parts)

    # ---------------------------------------------------------------- backtest simulation
    def simulate(self, row: dict) -> dict:
        """What a coach would click, derived from the TRUE statistics of a historical situation."""
        answers = {}
        for q in QUESTIONS:
            f = q["features"][0]                     # the question is judged on its main statistic
            v = row.get(f)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                answers[q["key"]] = SKIP
                continue
            lo, hi = self.cuts[f]
            answers[q["key"]] = "low" if v <= lo else ("high" if v >= hi else "mid")
        for q in DIRECT_QUESTIONS:                   # a coach knows these exactly
            v = row.get(q["feature"])
            lo, hi = q.get("clip", (-1, 1))
            answers[q["key"]] = SKIP if v is None or (isinstance(v, float) and np.isnan(v)) else int(max(lo, min(hi, v)))
        return answers
