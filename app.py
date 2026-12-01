"""FootballMind — chat interface for coaches.

Run:  streamlit run app.py

The coach just types the situation. Everything else happens in the backend (src/pipeline.py):
  safety guard -> parse message -> remember situation -> add live-video team shape (if configured)
  -> retrieve similar past cases -> statistical confidence + match outlook -> LLM explanation with citations.
The evaluation scripts use the same ChatSession, so what is evaluated is what the coach uses.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from llm import DEFAULT_MODEL  # noqa: E402
from pipeline import ChatSession  # noqa: E402
from retrieval import CaseIndex, load_cases  # noqa: E402
from visuals import SHORT, formation_change_figure, options_figure  # noqa: E402

st.set_page_config(page_title="FootballMind", page_icon="⚽", layout="centered", initial_sidebar_state="collapsed")
st.markdown("<style>[data-testid='stSidebar'],[data-testid='collapsedControl']{display:none}</style>",
            unsafe_allow_html=True)


@st.cache_resource
def index():
    return CaseIndex(ROOT / "data" / "chroma")


@st.cache_resource
def cases():
    return load_cases(ROOT / "data" / "processed" / "cases.csv")


ss = st.session_state
ss.setdefault("messages", [{"role": "assistant", "content":
    "Hi coach. Tell me the situation — **minute, score, your formation and what's going wrong** — "
    "and I'll check what worked in similar past matches.\n\n"
    "*e.g. \"65', we're losing 0-1, playing 4-3-3, we can't create chances\"*"}])
if "session" not in ss:
    # 'auto': video team shape available -> compare shapes (360 matches); otherwise minute + score over all matches,
    # refined by the coach's answers to the quick multiple-choice questions
    ss.session = ChatSession(index(), cases(), DEFAULT_MODEL, feature_set="auto", cv_dir=ROOT / "data" / "cv",
                             ask_mcq=True)
ss.setdefault("mcq_round", 0)


def show_evidence(ev: pd.DataFrame):
    with st.expander(f"Evidence: {len(ev)} similar past situations"):
        for _, r in ev.iterrows():
            st.markdown(f"**[{r['tag']}]** {'✅ improved' if r['improved'] else '❌ did not improve'} — {r['evidence']}")


def viz_spec(rec, before: str | None) -> dict:
    """What to draw for this recommendation (stored in the chat history, redrawn on every rerun)."""
    best = rec.best
    spec = {"actions": rec.actions, "baseline": rec.baseline, "before": before, "after": None, "note": None}
    if best is None:
        return spec
    target = best.get("typical_new_formation")
    if best["action_type"].startswith("shape_change") and isinstance(target, str):
        spec["after"] = target
    elif before:                                   # substitutions only: keep the shape
        spec["after"], spec["note"] = before, SHORT.get(best["action_type"], "")
    return spec


def show_visuals(v: dict):
    fig = formation_change_figure(v["before"], v["after"], v["note"])
    if fig is not None:
        st.pyplot(fig, clear_figure=True)
    fig = options_figure(v["actions"], v["baseline"])
    if fig is not None:
        st.pyplot(fig, clear_figure=True)


def answer_reply(out: dict) -> dict:
    reply = {"content": out["content"]}
    if out["kind"] == "answer":
        reply["evidence"] = out["evidence"]
        reply["viz"] = viz_spec(out["rec"], ss.session.situation.get("formation_before"))
    if out["kind"] == "mcq":
        ss.mcq_round += 1
        reply.update(mcq=out["questions"], ui=out["ui"], round=ss.mcq_round)
    return reply


def show_mcq(m: dict):
    """Clickable quick questions. Only the latest unanswered set is active; answered sets show the choices."""
    if m.get("answered"):
        st.caption(m["answered"])
        return
    if m["round"] != ss.mcq_round:
        return
    ui = m["ui"]
    with st.form(f"mcq_form_{m['round']}"):
        picks = {}
        for q in m["mcq"]:
            values = [v for v, _ in q["options"]]
            labels = dict(q["options"])
            picks[q["key"]] = st.radio(q["text"], values, index=len(values) - 1, horizontal=True,
                                       format_func=lambda v, lb=labels: lb[v], key=f"mcq_{m['round']}_{q['key']}")
        c1, c2 = st.columns([1, 1])
        go = c1.form_submit_button(ui["submit"], type="primary")
        skip = c2.form_submit_button(ui["skip_all"])
    if go or skip:
        answers = picks if go else {q["key"]: "skip" for q in m["mcq"]}
        chosen = [f"{q['text']} **{dict(q['options'])[answers[q['key']]]}**" for q in m["mcq"]
                  if answers[q["key"]] != "skip"]
        m["answered"] = " · ".join(chosen) if chosen else ui["skip_all"]
        with st.spinner("Checking similar past matches..."):
            out = ss.session.answer_mcq(answers)
        ss.messages.append({"role": "assistant", **answer_reply(out)})
        st.rerun()


def show_message(m: dict):
    st.markdown(m["content"])
    if m.get("mcq") is not None:
        show_mcq(m)
    if m.get("viz") is not None:
        show_visuals(m["viz"])
    if m.get("evidence") is not None:
        show_evidence(m["evidence"])


st.title("⚽ FootballMind")
for m in ss.messages:
    with st.chat_message(m["role"]):
        show_message(m)

if text := st.chat_input("Describe the situation or ask a follow-up... / পরিস্থিতি লিখুন..."):
    ss.messages.append({"role": "user", "content": text})
    with st.spinner("Checking similar past matches..."):
        out = ss.session.turn(text)
    ss.messages.append({"role": "assistant", **answer_reply(out)})
    st.rerun()
