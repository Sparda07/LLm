"""FootballMind — tactical assistant bot (Streamlit).

Run:  streamlit run app.py
Two input modes:
  * "Video (CV)"        : team shape from a processed broadcast clip (data/cv/features/*.json) + score/minute
  * "Historical replay" : pick a real past situation; its match is hidden from retrieval (leave-one-match-out)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from llm import DEFAULT_MODEL, ask_llm, build_context, evidence_list, ollama_available, template_answer  # noqa: E402
from recommender import recommend  # noqa: E402
from retrieval import SHAPE, CaseIndex, load_cases  # noqa: E402

st.set_page_config(page_title="FootballMind", page_icon="⚽", layout="wide")


@st.cache_resource
def resources():
    return CaseIndex(ROOT / "data" / "chroma"), load_cases(ROOT / "data" / "processed" / "cases.csv")


index, cases = resources()
FORMATIONS = sorted(cases["formation_before"].value_counts().head(15).index)

# ------------------------------------------------------------------ sidebar: build the query state
st.sidebar.title("⚽ FootballMind")
mode = st.sidebar.radio("Input", ["Video (CV)", "Historical replay"])
state, exclude, truth = {}, None, None

if mode == "Video (CV)":
    files = sorted((ROOT / "data" / "cv" / "features").glob("*.json"))
    if not files:
        st.sidebar.warning("No CV features yet. Copy MyDrive/footballmind_cv/features/*.json "
                           "to data/cv/features/ after running the Colab notebook.")
    else:
        f = st.sidebar.selectbox("Processed clip", files, format_func=lambda p: p.stem)
        teams = json.loads(f.read_text())["teams"]
        side = st.sidebar.selectbox("Our team", list(teams), format_func=lambda s: f"{'defends left' if s == 'L' else 'defends right'} (team {teams[s]['team_id']})")
        state.update({f"all_{k}": teams[side].get(k) for k in SHAPE})
    c1, c2 = st.sidebar.columns(2)
    gf = c1.number_input("Our goals", 0, 10, 0)
    ga = c2.number_input("Their goals", 0, 10, 1)
    state.update(minute=st.sidebar.slider("Minute", 1, 95, 65), goals_for=gf, goals_against=ga,
                 formation_before=st.sidebar.selectbox("Our formation", FORMATIONS),
                 opp_formation=st.sidebar.selectbox("Opponent formation", FORMATIONS))
    fset = "cv"
else:
    pool = cases[(~cases.is_control) & cases.struggling].sort_values(["competition", "match", "minute"])
    pick = st.sidebar.selectbox("Situation", pool.index,
                                format_func=lambda i: f"{pool.at[i, 'match']} — {pool.at[i, 'team']} {pool.at[i, 'minute']}'")
    row = pool.loc[pick]
    state, exclude = row.to_dict(), int(row["match_id"])
    truth = row
    fset = st.sidebar.radio("Features", ["full", "cv"], help="cv = only minute, score and team shape (what video gives)")

use_llm = st.sidebar.toggle("Use LLM (Ollama)", value=ollama_available())
model = st.sidebar.text_input("Model", DEFAULT_MODEL)

# ------------------------------------------------------------------ main panel
st.title("Tactical recommendation")
s = state
st.markdown(f"**Minute {s['minute']}** · score **{s['goals_for']}–{s['goals_against']}** · "
            f"formation **{s.get('formation_before', '?')}** vs **{s.get('opp_formation', '?')}** · features: `{fset}`")

if st.button("Get recommendation", type="primary") or "rec" in st.session_state and st.session_state.get("key") == str(s):
    if st.session_state.get("key") != str(s):
        st.session_state.rec = recommend(index, s, fset, exclude_match=exclude)
        st.session_state.key, st.session_state.chat = str(s), []
        rec = st.session_state.rec
        with st.spinner("Writing explanation..."):
            try:
                st.session_state.answer = ask_llm(rec, model=model) if use_llm else template_answer(rec)
            except Exception as e:
                st.session_state.answer = template_answer(rec) + f"\n\n_(LLM unavailable: {e})_"
    rec = st.session_state.rec
    for n in rec.notes:
        st.info(n)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Recommendation")
        st.markdown(st.session_state.answer)
        if truth is not None:
            st.caption(f"What really happened: **{truth['action_type']}** → "
                       f"{'improved' if truth['improved'] else 'did not improve'}")
    with right:
        st.subheader("Evidence-based confidence")
        b = rec.baseline
        st.metric("No-change baseline (similar situations)", f"{b['rate']:.0%}", f"{b['improved']}/{b['n']} improved", delta_color="off")
        if len(rec.actions):
            show = rec.actions[["action_text", "n_cases", "n_improved", "success_rate", "confidence", "confidence_level", "typical_new_formation"]]
            st.dataframe(show.rename(columns={"action_text": "action", "confidence": "P(better than no change)"}).round(2),
                         hide_index=True, width="stretch")

    st.subheader("Retrieved evidence")
    for _, r in evidence_list(rec).iterrows():
        st.markdown(f"**[{r['tag']}]** {'✅' if r['improved'] else '❌'} `{r['action_type']}` — {r['evidence']}  \n"
                    f"<small>distance {r['distance']:.2f}</small>", unsafe_allow_html=True)

    # follow-up chat, grounded in the same evidence
    st.subheader("Ask a follow-up")
    for m in st.session_state.chat:
        st.chat_message(m["role"]).markdown(m["content"])
    if q := st.chat_input("e.g. Which position should the substitute play?"):
        st.session_state.chat.append({"role": "user", "content": q})
        try:
            a = ask_llm(rec, question=q, model=model, history=st.session_state.chat[:-1]) if use_llm \
                else "Follow-up questions need the LLM (start Ollama)."
        except Exception as e:
            a = f"LLM unavailable: {e}"
        st.session_state.chat.append({"role": "assistant", "content": a})
        st.rerun()

    with st.expander("Exact context sent to the LLM"):
        st.code(build_context(rec))
