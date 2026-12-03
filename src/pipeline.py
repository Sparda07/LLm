"""One conversation with the coach. Used by BOTH the Streamlit app and the evaluation scripts,
so what we evaluate is exactly what the coach uses.

Flow:  message -> (guard) -> parse minute/score/formation -> ask for anything essential that is missing
       -> [ask_mcq] quick multiple-choice questions about the last 15 minutes -> recommendation
       -> follow-up questions about the same recommendation.

turn(text) / answer_mcq(answers) -> dict with
    kind     : "refusal" | "ask" | "mcq" | "answer" | "followup" | "error"
    content  : the reply text (in the coach's language)
    questions: for kind == "mcq", [{"key", "text", "options": [(value, label), ...]}]
    context  : the exact evidence text the LLM saw (for faithfulness / citation checks)
    rec      : the Recommendation (for answers)
    latency_s
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from chat import ask_for_missing, guard, language, live_video_features, missing_fields, parse_message
from llm import (DEFAULT_MODEL, ask_llm, bangla_summary, build_context, ensure_citations, evidence_list,
                 ollama_available, template_answer)
from mcq import MCQ, SKIP, UI
from recommender import recommend
from retrieval import CaseIndex

SITUATION_KEYS = ("minute", "goals_for", "goals_against", "formation_before", "opp_formation")


class ChatSession:
    def __init__(self, index: CaseIndex, cases: pd.DataFrame, model: str = DEFAULT_MODEL,
                 feature_set: str = "auto", cv_dir: Path | None = None, use_llm: bool | None = None,
                 exclude_match: int | None = None, shape_override: dict | None = None, ask_mcq: bool = False):
        self.index, self.cases, self.model, self.feature_set = index, cases, model, feature_set
        self.cv_dir, self.exclude_match, self.shape_override = cv_dir, exclude_match, shape_override
        self.use_llm = ollama_available() if use_llm is None else use_llm
        self.ask_mcq = ask_mcq
        self.mcq = MCQ(cases) if ask_mcq else None
        self.situation, self.rec, self.thread = {}, None, []
        self.lang, self.mcq_answers, self.pending_text = "en", {}, None
        self.on_text = None      # set by the app: callback(text_so_far) to stream the answer to the screen

    def _shape(self) -> dict:
        if self.shape_override is not None:
            return self.shape_override
        return live_video_features(self.cv_dir)[0] if self.cv_dir else {}

    def turn(self, text: str) -> dict:
        t0 = time.time()
        out = self._turn(text)
        out["latency_s"] = time.time() - t0
        return out

    def answer_mcq(self, answers: dict) -> dict:
        """Coach submitted the quick questions (values from MCQ.questions; 'skip' = don't know)."""
        t0 = time.time()
        if answers.get("formation") not in (None, SKIP):
            self.situation["formation_before"] = answers["formation"]
        self.mcq_answers = {k: v for k, v in answers.items() if k != "formation"}
        out = self._recommend(self.pending_text or "")
        out["latency_s"] = time.time() - t0
        return out

    # ------------------------------------------------------------------ internals
    def _turn(self, text: str) -> dict:
        self.lang = language(text) if text.strip() else self.lang
        refusal = guard(text, has_situation=bool(self.situation))
        if refusal:
            return {"kind": "refusal", "content": refusal}
        new = parse_message(text, use_llm=self.use_llm, model=self.model)
        changed = any(self.situation.get(k) != v for k, v in new.items())
        self.situation.update(new)
        miss = missing_fields(self.situation)
        if miss:
            return {"kind": "ask", "content": ask_for_missing(miss, self.lang), "parsed": dict(self.situation)}

        if changed or self.rec is None:
            if self.ask_mcq:                      # ask the quick questions before recommending
                self.pending_text = text
                qs = self.mcq.questions(self.lang, need_formation=not self.situation.get("formation_before"))
                return {"kind": "mcq", "content": UI[self.lang]["intro"], "questions": qs,
                        "ui": UI[self.lang], "parsed": dict(self.situation)}
            return self._recommend(text)

        if not self.use_llm:
            return {"kind": "followup", "content": "I can only answer follow-up questions when the language model "
                                                    "is running. Tell me a new minute or score and I'll re-analyse.",
                    "rec": self.rec, "context": build_context(self.rec)}
        try:
            reply = ask_llm(self.rec, question=text, model=self.model, history=self.thread, on_text=self.on_text)
        except Exception as e:
            return {"kind": "error", "content": f"Sorry, I couldn't answer that right now ({e})."}
        self.thread += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        return {"kind": "followup", "content": reply, "rec": self.rec, "context": build_context(self.rec)}

    # ------------------------------------------------------------------ chat history
    def snapshot(self) -> dict:
        """Everything needed to continue this conversation later (JSON-safe)."""
        return {"situation": self.situation, "lang": self.lang, "mcq_answers": self.mcq_answers,
                "pending_text": self.pending_text, "thread": self.thread, "has_rec": self.rec is not None}

    def restore(self, snap: dict) -> None:
        """Continue a saved conversation: state back, recommendation rebuilt (deterministic, no LLM call)."""
        self.situation = dict(snap.get("situation") or {})
        self.lang, self.mcq_answers = snap.get("lang", "en"), dict(snap.get("mcq_answers") or {})
        self.pending_text, self.thread = snap.get("pending_text"), list(snap.get("thread") or [])
        if snap.get("has_rec") and not missing_fields(self.situation):
            state, fset = self._state(self.pending_text or "")
            self.rec = recommend(self.index, state, fset, exclude_match=self.exclude_match, cases=self.cases)

    def _state(self, text: str) -> tuple[dict, str]:
        state = {k: self.situation.get(k) for k in SITUATION_KEYS}
        state["problem"] = text
        state.update(self._shape())
        fset = self.feature_set
        if self.mcq is not None:
            stats = self.mcq.answers_to_state(self.mcq_answers)
            if stats:                              # coach answered at least one question -> use those statistics
                state.update(stats)
                state["coach_answers"] = MCQ.describe(self.mcq_answers)
                if fset == "auto" and not any(k.startswith("all_") for k in state):
                    fset = "mcq"
        return state, fset

    def _recommend(self, text: str) -> dict:
        state, fset = self._state(text)
        self.rec = recommend(self.index, state, fset, exclude_match=self.exclude_match, cases=self.cases)
        reply, source, llm_error = None, "template", None
        # Bangla: the reliable Bangla summary is shown first (instantly), the LLM details stream below it
        prefix = (bangla_summary(self.rec) + "\n\n---\n**Details (English):**\n\n") if self.lang == "bn" else ""
        stream = (lambda t: self.on_text(prefix + t)) if self.on_text else None
        if stream and prefix:
            stream("")
        if self.use_llm:
            for _ in range(2):                     # one retry: Ollama can be briefly busy (e.g. loading the model)
                try:
                    reply, source = ask_llm(self.rec, question=text, model=self.model, on_text=stream), "llm"
                    break
                except Exception as e:
                    llm_error = repr(e)
        if reply is None:
            reply = template_answer(self.rec)
        reply = prefix + ensure_citations(reply, self.rec)
        self.thread = [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        return {"kind": "answer", "content": reply, "source": source, "llm_error": llm_error, "rec": self.rec,
                "context": build_context(self.rec), "evidence": evidence_list(self.rec),
                "parsed": dict(self.situation)}
