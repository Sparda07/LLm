"""FootballMind — chat interface for coaches.

Run:  streamlit run app.py

The coach just types the situation. Everything else happens in the backend (src/pipeline.py):
  safety guard -> parse message -> remember situation -> quick multiple-choice questions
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

# ------------------------------------------------------------------ look & feel
# Pitch-green accent on a calm neutral base. Colours are translucent tints so the same CSS works in
# Streamlit's light AND dark theme (text colour always comes from the theme).
st.html("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root { --fm-accent: #18a058; --fm-accent-soft: rgba(24,160,88,.10); --fm-accent-line: rgba(24,160,88,.32);
        --fm-line: rgba(127,127,127,.20); --fm-card: rgba(127,127,127,.045); }
html, body, [class*="css"], .stMarkdown, .stChatMessage, button, input, textarea { font-family: "Inter", system-ui, sans-serif; }
h1, h2, h3, .fm-title { font-family: "Space Grotesk", "Inter", sans-serif !important; letter-spacing: -.01em; }
[data-testid="stSidebar"], [data-testid="collapsedControl"], #MainMenu, footer { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 860px; padding-top: 1.6rem; padding-bottom: 6rem; }

/* hero */
.fm-hero { display: flex; gap: 16px; align-items: center; padding: 18px 20px; border-radius: 20px;
           border: 1px solid var(--fm-accent-line);
           background: linear-gradient(135deg, rgba(24,160,88,.16), rgba(24,160,88,.03) 60%); }
.fm-logo { width: 54px; height: 54px; flex: 0 0 54px; border-radius: 16px; display: grid; place-items: center;
           font-size: 28px; background: var(--fm-accent); box-shadow: 0 6px 18px rgba(24,160,88,.35); }
.fm-title { font-size: 1.65rem; font-weight: 700; line-height: 1.1; }
.fm-sub { opacity: .75; font-size: .92rem; margin-top: 4px; }
.fm-chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 4px; }
.fm-chip { font-size: .78rem; padding: 4px 11px; border-radius: 999px; border: 1px solid var(--fm-line);
           background: var(--fm-card); font-variant-numeric: tabular-nums; }
.fm-chip b { color: var(--fm-accent); }
.fm-section { font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; opacity: .6; margin: 18px 0 6px; }

/* chat bubbles */
div[data-testid="stChatMessage"] { border: 1px solid var(--fm-line); border-radius: 18px; padding: 14px 16px;
                                   background: var(--fm-card); margin-bottom: 10px; }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--fm-accent-soft); border-color: var(--fm-accent-line); margin-left: 10%; }
[data-testid="stChatMessageAvatarAssistant"] { background: var(--fm-accent) !important; border-radius: 10px; }
[data-testid="stChatMessageAvatarUser"] { border-radius: 10px; }
div[data-testid="stChatMessage"] p { line-height: 1.6; }

/* figures, expanders, forms */
[data-testid="stImage"] img { border-radius: 14px; border: 1px solid var(--fm-line); }
[data-testid="stExpander"] details { border-radius: 14px; border: 1px solid var(--fm-line); }
[data-testid="stForm"] { border-radius: 16px; border: 1px solid var(--fm-accent-line); background: var(--fm-card); padding: 6px 14px 14px; }
[data-testid="stForm"] label p { font-weight: 600; }
.stButton button, [data-testid="stFormSubmitButton"] button { border-radius: 999px; }
[data-testid="stChatInput"] textarea { font-size: .95rem; }
[data-testid="stCaptionContainer"] { opacity: .8; }
</style>
""")


@st.cache_resource
def index():
    return CaseIndex(ROOT / "data" / "chroma")


@st.cache_resource
def cases():
    return load_cases(ROOT / "data" / "processed" / "cases.csv")


WELCOME = ("Hi coach 👋 Tell me the situation — **minute, score, your formation and what's going wrong**. "
           "I'll ask a few quick questions and then show what worked in similar past matches.\n\n"
           "আপনি বাংলাতেও লিখতে পারেন।")
EXAMPLES = ["70', losing 0-1, we play 4-3-3 and can't create chances",
            "৮০ মিনিট, ১-২ এ পিছিয়ে আছি, কী করব?",
            "55', 1-1, 4-2-3-1, they press us very high"]


def new_session():
    ss.messages = [{"role": "assistant", "content": WELCOME}]
    # 'auto': live-video team shape if configured, else minute + score refined by the quick questions
    ss.session = ChatSession(index(), cases(), DEFAULT_MODEL, feature_set="auto", cv_dir=ROOT / "data" / "cv",
                             ask_mcq=True)
    ss.mcq_round = 0


ss = st.session_state
if "session" not in ss:
    new_session()


# ------------------------------------------------------------------ rendering helpers
def show_evidence(ev: pd.DataFrame):
    n_ok = int(ev["improved"].astype(bool).sum())
    with st.expander(f"📚 Evidence — {len(ev)} similar past situations ({n_ok} improved)"):
        for _, r in ev.iterrows():
            st.markdown(f"**[{r['tag']}]** {'✅' if r['improved'] else '❌'} {r['evidence']}")


def viz_spec(rec, before: str | None) -> dict:
    """What to draw for this recommendation (stored in the chat history)."""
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


def render_png(fig) -> bytes:
    import io
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def show_visuals(v: dict):
    # draw each figure ONCE and keep the PNG: Streamlit re-runs the whole page on every message
    if "png" not in v:
        figs = [formation_change_figure(v["before"], v["after"], v["note"]), options_figure(v["actions"], v["baseline"])]
        v["png"] = [render_png(f) for f in figs if f is not None]
    if not v["png"]:
        return
    tabs = st.tabs(["🧭 Tactics board", "📊 Options vs no change"][:len(v["png"])])
    for tab, png in zip(tabs, v["png"]):
        with tab:
            st.image(png, width="stretch")


def answer_reply(out: dict) -> dict:
    reply = {"content": out["content"]}
    if out["kind"] == "answer":
        reply["evidence"] = out["evidence"]
        reply["viz"] = viz_spec(out["rec"], ss.session.situation.get("formation_before"))
    if out["kind"] == "mcq":
        ss.mcq_round += 1
        reply.update(mcq=out["questions"], ui=out["ui"], round=ss.mcq_round)
    return reply


def run_streaming(call):
    """Run a session call while streaming the LLM text into a placeholder (first words after a few seconds)."""
    ph = st.empty()
    ph.markdown("⏳ *Checking similar past matches...*")
    ss.session.on_text = lambda t: ph.markdown(t + " ▌")
    try:
        return call()
    finally:
        ss.session.on_text = None


def show_mcq(m: dict):
    """Quick questions as one-click button groups. Only the latest unanswered set is active."""
    if m.get("answered"):
        st.caption("✔ " + m["answered"])
        return
    if m["round"] != ss.mcq_round:
        return
    ui = m["ui"]
    with st.form(f"mcq_form_{m['round']}", border=False):
        picks = {}
        for q in m["mcq"]:
            values = [v for v, _ in q["options"]]
            labels = dict(q["options"])
            picks[q["key"]] = st.segmented_control(q["text"], values, default=values[-1],
                                                   format_func=lambda v, lb=labels: lb[v],
                                                   key=f"mcq_{m['round']}_{q['key']}")
        c1, c2, _ = st.columns([1.3, 1.2, 2])
        go = c1.form_submit_button(ui["submit"], type="primary", width="stretch")
        skip = c2.form_submit_button(ui["skip_all"], width="stretch")
    if go or skip:
        answers = {k: (v or "skip") for k, v in picks.items()} if go else {q["key"]: "skip" for q in m["mcq"]}
        chosen = [f"{q['text']} **{dict(q['options'])[answers[q['key']]]}**" for q in m["mcq"]
                  if answers[q["key"]] != "skip"]
        m["answered"] = " · ".join(chosen) if chosen else ui["skip_all"]
        with st.chat_message("assistant"):
            out = run_streaming(lambda: ss.session.answer_mcq(answers))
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


# ------------------------------------------------------------------ page
n_matches = cases()["match_id"].nunique()
n_cases = len(cases())
head, reset = st.columns([5, 1], vertical_alignment="center")
with head:
    st.html(f"""
    <div class="fm-hero">
      <div class="fm-logo">⚽</div>
      <div>
        <div class="fm-title">FootballMind</div>
        <div class="fm-sub">Evidence-based tactical assistant — what worked in similar professional matches</div>
      </div>
    </div>
    <div class="fm-chips">
      <span class="fm-chip"><b>{n_matches:,}</b> matches</span>
      <span class="fm-chip"><b>{n_cases:,}</b> past situations</span>
      <span class="fm-chip">Confidence vs <b>no change</b></span>
      <span class="fm-chip">English · বাংলা</span>
    </div>""")
with reset:
    if st.button("New chat", icon=":material/add_comment:", width="stretch"):
        new_session()
        st.rerun()

for m in ss.messages:
    with st.chat_message(m["role"]):
        show_message(m)

# example prompts on an empty conversation
text = None
if len(ss.messages) == 1:
    st.html('<div class="fm-section">Try an example</div>')
    for col, ex in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        if col.button(ex, width="stretch"):
            text = ex

text = st.chat_input("Describe the situation… / পরিস্থিতি লিখুন…") or text
if text:
    ss.messages.append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant"):
        out = run_streaming(lambda: ss.session.turn(text))
    ss.messages.append({"role": "assistant", **answer_reply(out)})
    st.rerun()
