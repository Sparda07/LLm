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
    # 'auto': video team shape available -> compare shapes (360 matches); otherwise minute + score over all matches
    ss.session = ChatSession(index(), cases(), DEFAULT_MODEL, feature_set="auto", cv_dir=ROOT / "data" / "cv")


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


def show_message(m: dict):
    st.markdown(m["content"])
    if m.get("viz") is not None:
        show_visuals(m["viz"])
    if m.get("evidence") is not None:
        show_evidence(m["evidence"])


st.title("⚽ FootballMind")
for m in ss.messages:
    with st.chat_message(m["role"]):
        show_message(m)

if text := st.chat_input("Describe the situation or ask a follow-up..."):
    ss.messages.append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant"):
        with st.spinner("Checking similar past matches..."):
            out = ss.session.turn(text)
        reply = {"content": out["content"]}
        if out["kind"] == "answer":
            reply["evidence"] = out["evidence"]
            reply["viz"] = viz_spec(out["rec"], ss.session.situation.get("formation_before"))
        show_message(reply)
    ss.messages.append({"role": "assistant", **reply})
