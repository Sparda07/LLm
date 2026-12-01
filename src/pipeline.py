"""One conversation with the coach. Used by BOTH the Streamlit app and the evaluation scripts,
so what we evaluate is exactly what the coach uses.

turn(text) -> dict with
    kind     : "refusal" | "ask" | "answer" | "followup" | "error"
    content  : the reply text
    context  : the exact evidence text the LLM saw (for faithfulness / citation checks)
    rec      : the Recommendation (for answers)
    latency_s
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from chat import ask_for_missing, guard, live_video_features, missing_fields, parse_message
import re

from llm import (DEFAULT_MODEL, ask_llm, bangla_summary, build_context, ensure_citations, evidence_list,
                 ollama_available, template_answer)

BN = re.compile(r"[ঀ-৿]")
from recommender import recommend
from retrieval import CaseIndex

SITUATION_KEYS = ("minute", "goals_for", "goals_against", "formation_before", "opp_formation")


class ChatSession:
    def __init__(self, index: CaseIndex, cases: pd.DataFrame, model: str = DEFAULT_MODEL,
                 feature_set: str = "auto", cv_dir: Path | None = None, use_llm: bool | None = None,
                 exclude_match: int | None = None, shape_override: dict | None = None):
        self.index, self.cases, self.model, self.feature_set = index, cases, model, feature_set
        self.cv_dir, self.exclude_match, self.shape_override = cv_dir, exclude_match, shape_override
        self.use_llm = ollama_available() if use_llm is None else use_llm
        self.situation, self.rec, self.thread = {}, None, []

    def _shape(self) -> dict:
        if self.shape_override is not None:
            return self.shape_override
        return live_video_features(self.cv_dir)[0] if self.cv_dir else {}

    def turn(self, text: str) -> dict:
        t0 = time.time()
        out = self._turn(text)
        out["latency_s"] = time.time() - t0
        return out

    def _turn(self, text: str) -> dict:
        refusal = guard(text, has_situation=bool(self.situation))
        if refusal:
            return {"kind": "refusal", "content": refusal}
        new = parse_message(text, use_llm=self.use_llm, model=self.model)
        changed = any(self.situation.get(k) != v for k, v in new.items())
        self.situation.update(new)
        miss = missing_fields(self.situation)
        if miss:
            return {"kind": "ask", "content": ask_for_missing(miss), "parsed": dict(self.situation)}

        if changed or self.rec is None:
            state = {k: self.situation.get(k) for k in SITUATION_KEYS}
            state["problem"] = text
            state.update(self._shape())
            self.rec = recommend(self.index, state, self.feature_set, exclude_match=self.exclude_match,
                                 cases=self.cases)
            try:
                reply = ask_llm(self.rec, question=text, model=self.model) if self.use_llm else template_answer(self.rec)
                source = "llm" if self.use_llm else "template"
            except Exception:
                reply, source = template_answer(self.rec), "template"
            reply = ensure_citations(reply, self.rec)
            if BN.search(text):   # coach wrote Bangla: reliable Bangla summary first, LLM details in English
                reply = bangla_summary(self.rec) + "\n\n---\n**Details (English):**\n\n" + reply
            self.thread = [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
            return {"kind": "answer", "content": reply, "source": source, "rec": self.rec,
                    "context": build_context(self.rec), "evidence": evidence_list(self.rec),
                    "parsed": dict(self.situation)}

        if not self.use_llm:
            return {"kind": "followup", "content": "I can only answer follow-up questions when the language model "
                                                    "is running. Tell me a new minute or score and I'll re-analyse.",
                    "rec": self.rec, "context": build_context(self.rec)}
        try:
            reply = ask_llm(self.rec, question=text, model=self.model, history=self.thread)
        except Exception as e:
            return {"kind": "error", "content": f"Sorry, I couldn't answer that right now ({e})."}
        self.thread += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        return {"kind": "followup", "content": reply, "rec": self.rec, "context": build_context(self.rec)}
