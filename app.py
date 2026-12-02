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
import history  # noqa: E402
from llm import DEFAULT_MODEL  # noqa: E402
from pipeline import ChatSession  # noqa: E402
from retrieval import CaseIndex, load_cases  # noqa: E402
from visuals import SHORT, formation_change_figure, options_figure  # noqa: E402

st.set_page_config(page_title="FootballMind", page_icon="⚽", layout="centered", initial_sidebar_state="collapsed")

BOT_AVATAR = ROOT / "assets" / "bot.svg"          # football + neural-network logo
BOT_IMG = "data:image/svg+xml;base64," + __import__("base64").b64encode(BOT_AVATAR.read_bytes()).decode()


def chat(role: str):
    """Chat bubble with the FootballMind logo for the assistant and a clean icon for the coach."""
    return st.chat_message(role, avatar=str(BOT_AVATAR) if role == "assistant" else ":material/sports:")

# ------------------------------------------------------------------ look & feel
# Pitch-green accent on a calm neutral base. Colours are translucent tints so the same CSS works in
# Streamlit's light AND dark theme (text colour always comes from the theme).
st.html("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root { --fm-accent: #22c06a; --fm-accent-2: #5ee6a0; --fm-accent-soft: rgba(34,192,106,.12);
        --fm-accent-line: rgba(34,192,106,.35); --fm-line: rgba(255,255,255,.09); --fm-card: rgba(255,255,255,.035);
        --fm-glow: 0 0 0 1px rgba(34,192,106,.25), 0 10px 40px rgba(34,192,106,.12);
        --fm-ease: cubic-bezier(.2,.8,.2,1); }
html, body, [class*="css"], .stMarkdown, .stChatMessage, button, input, textarea { font-family: "Inter", system-ui, sans-serif; }
h1, h2, h3, .fm-title { font-family: "Space Grotesk", "Inter", sans-serif !important; letter-spacing: -.01em; }
[data-testid="stSidebar"], [data-testid="collapsedControl"], #MainMenu, footer { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 860px; padding-top: 1.6rem; padding-bottom: 6rem; }

/* soft moving light behind the page */
.stApp { background: repeating-linear-gradient(90deg, rgba(255,255,255,.012) 0 80px, transparent 80px 160px),
                      radial-gradient(120% 80% at 50% -10%, #10241a 0%, #0a110e 55%) fixed; }
.stApp::before { content: ""; position: fixed; inset: -20% -10% auto -10%; height: 70vh; z-index: 0; pointer-events: none;
  background: radial-gradient(40% 50% at 20% 30%, rgba(34,192,106,.22), transparent 70%),
              radial-gradient(35% 45% at 80% 20%, rgba(94,230,160,.12), transparent 70%);
  filter: blur(10px); animation: fm-aurora 18s ease-in-out infinite alternate; }
@keyframes fm-aurora { to { transform: translate3d(4%, 3%, 0) scale(1.08); } }

/* keyframes */
@keyframes fm-rise { from { opacity: 0; transform: translateY(12px) scale(.985); } to { opacity: 1; transform: none; } }
@keyframes fm-fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes fm-roll { from { transform: scale(.4) rotate(-25deg); opacity: 0; } 60% { transform: scale(1.08) rotate(4deg); opacity: 1; } to { transform: none; } }
@keyframes fm-float { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }
@keyframes fm-ring { 0% { box-shadow: 0 0 0 0 rgba(34,192,106,.55); } 70%, 100% { box-shadow: 0 0 0 14px rgba(34,192,106,0); } }
@keyframes fm-shine { from { background-position: 200% 0; } to { background-position: -200% 0; } }
@keyframes fm-grow { from { transform: scaleX(0); } }
@keyframes fm-dot { 0%, 80%, 100% { transform: translateY(0); opacity: .35; } 40% { transform: translateY(-5px); opacity: 1; } }
@keyframes fm-blink { 50% { opacity: 0; } }

/* hero */
.fm-hero { position: relative; display: flex; gap: 16px; align-items: center; padding: 18px 20px; border-radius: 22px;
           border: 1px solid var(--fm-accent-line); overflow: hidden; animation: fm-rise .6s var(--fm-ease) both;
           background: linear-gradient(135deg, rgba(34,192,106,.20), rgba(10,17,14,.6) 65%); box-shadow: var(--fm-glow); }
.fm-hero::after { content: ""; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(110deg, transparent 30%, rgba(255,255,255,.07) 45%, transparent 60%);
  background-size: 250% 100%; animation: fm-shine 6s ease-in-out infinite; }
.fm-pitch { position: absolute; right: -30px; top: 50%; width: 170px; height: 170px; transform: translateY(-50%);
            border: 2px solid var(--fm-accent-line); border-radius: 50%; opacity: .55; pointer-events: none; }
.fm-pitch::before { content: ""; position: absolute; left: 50%; top: -40px; bottom: -40px; border-left: 2px solid var(--fm-accent-line); }
.fm-logo { width: 56px; height: 56px; flex: 0 0 56px; border-radius: 18px; display: grid; place-items: center;
           font-size: 30px; background: linear-gradient(145deg, var(--fm-accent-2), var(--fm-accent));
           box-shadow: 0 8px 26px rgba(34,192,106,.45); animation: fm-ring 2.6s ease-out 1s infinite; }
.fm-logo { background: none !important; }
.fm-logo img { display: block; width: 56px; height: 56px; border-radius: 18px; animation: fm-roll .9s var(--fm-ease) both, fm-float 3.2s ease-in-out 1s infinite; }
.fm-title { font-size: 1.7rem; font-weight: 700; line-height: 1.1; color: #f2f8f4; text-shadow: 0 0 24px rgba(34,192,106,.25); }
.fm-sub { opacity: .75; font-size: .92rem; margin-top: 4px; }
.fm-live { display: inline-flex; align-items: center; gap: 6px; font-size: .72rem; font-weight: 600; letter-spacing: .06em;
           text-transform: uppercase; color: var(--fm-accent); margin-bottom: 4px; }
.fm-live i { width: 7px; height: 7px; border-radius: 50%; background: var(--fm-accent); animation: fm-ring 1.8s ease-out infinite; }
.fm-chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 4px; }
.fm-chip { font-size: .78rem; padding: 5px 12px; border-radius: 999px; border: 1px solid var(--fm-line);
           background: var(--fm-card); font-variant-numeric: tabular-nums; animation: fm-rise .5s var(--fm-ease) both;
           transition: border-color .2s, transform .2s; }
.fm-chip:hover { border-color: var(--fm-accent-line); transform: translateY(-1px); }
.fm-chip:nth-child(1) { animation-delay: .15s; } .fm-chip:nth-child(2) { animation-delay: .25s; }
.fm-chip:nth-child(3) { animation-delay: .35s; } .fm-chip:nth-child(4) { animation-delay: .45s; }
.fm-chip:nth-child(5) { animation-delay: .55s; }
.fm-chip b { color: var(--fm-accent); }
.fm-section { font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; opacity: .6; margin: 18px 0 6px;
              animation: fm-fade .6s .5s both; }

/* chat bubbles */
div[data-testid="stChatMessage"] { border: 1px solid var(--fm-line); border-radius: 18px; padding: 14px 16px;
                                   background: var(--fm-card); margin-bottom: 10px; backdrop-filter: blur(6px);
                                   animation: fm-rise .45s var(--fm-ease) both; transition: border-color .25s, box-shadow .25s; }
div[data-testid="stChatMessage"]:hover { border-color: var(--fm-accent-line); box-shadow: var(--fm-glow); }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--fm-accent-soft); border-color: var(--fm-accent-line); margin-left: 10%; }
[data-testid="stChatMessageAvatarAssistant"] { background: linear-gradient(145deg, var(--fm-accent-2), var(--fm-accent)) !important; border-radius: 10px; }
[data-testid="stChatMessageAvatarUser"] { border-radius: 10px; }
[data-testid="stChatMessageAvatarCustom"] { border-radius: 10px; box-shadow: 0 0 16px rgba(34,192,106,.45); }
[data-testid="stChatMessageAvatarIcon"], [data-testid="stChatMessageAvatarUser"] {
    border-radius: 10px; background: rgba(255,255,255,.06) !important; border: 1px solid var(--fm-accent-line); color: var(--fm-accent-2); }
div[data-testid="stChatMessage"] p { line-height: 1.6; }

/* typing indicator + streaming cursor */
.fm-typing { display: inline-flex; align-items: center; gap: 10px; opacity: .85; font-size: .92rem; }
.fm-dots { display: inline-flex; gap: 4px; }
.fm-dots i { width: 7px; height: 7px; border-radius: 50%; background: var(--fm-accent); animation: fm-dot 1.2s infinite; }
.fm-dots i:nth-child(2) { animation-delay: .15s; } .fm-dots i:nth-child(3) { animation-delay: .3s; }
.fm-cursor { display: inline-block; width: .55em; height: 1.05em; vertical-align: -.15em; margin-left: 2px;
             background: var(--fm-accent); border-radius: 2px; animation: fm-blink 1s steps(1) infinite; }

/* recommendation summary card */
.fm-card { border: 1px solid var(--fm-accent-line); border-radius: 18px; padding: 14px 16px; margin: 6px 0 12px;
           box-shadow: var(--fm-glow); background: linear-gradient(135deg, rgba(34,192,106,.14), rgba(255,255,255,.02)); animation: fm-rise .55s var(--fm-ease) both; }
.fm-card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.fm-kicker { font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; opacity: .65; }
.fm-card-title { font-family: "Space Grotesk", "Inter", sans-serif; font-size: 1.2rem; font-weight: 600; margin: 4px 0 10px; }
.fm-pill { font-size: .72rem; font-weight: 600; padding: 3px 10px; border-radius: 999px; border: 1px solid currentColor; }
.fm-pill-high { color: #5ee6a0; } .fm-pill-medium { color: #f0b44a; } .fm-pill-low, .fm-pill-insufficient { color: #9aa79f; }
.fm-bar-row { display: grid; grid-template-columns: 100px 1fr 46px; align-items: center; gap: 10px; margin: 6px 0; font-size: .86rem; }
.fm-bar-row b { text-align: right; font-variant-numeric: tabular-nums; }
.fm-bar { height: 10px; border-radius: 999px; background: rgba(255,255,255,.07); overflow: hidden; }
.fm-fill { height: 100%; border-radius: 999px; transform-origin: left; animation: fm-grow 1.1s var(--fm-ease) .2s both;
           background: linear-gradient(90deg, var(--fm-accent), var(--fm-accent-2)); box-shadow: 0 0 12px rgba(34,192,106,.55); }
.fm-fill-base { background: rgba(255,255,255,.28); box-shadow: none; animation-delay: .35s; }
.fm-card-foot { font-size: .78rem; opacity: .7; margin-top: 8px; }

/* figures, expanders, forms, buttons */
[data-testid="stImage"] img { border-radius: 14px; border: 1px solid var(--fm-accent-line); animation: fm-rise .6s var(--fm-ease) both; }
[data-testid="stExpander"] details { border-radius: 14px; border: 1px solid var(--fm-line); transition: border-color .2s; }
[data-testid="stExpander"] details:hover { border-color: var(--fm-accent-line); }
[data-testid="stForm"] { border-radius: 18px; border: 1px solid var(--fm-accent-line); background: var(--fm-card);
                         padding: 6px 14px 14px; animation: fm-rise .5s var(--fm-ease) both; }
[data-testid="stForm"] label p { font-weight: 600; }
.stButton button, [data-testid="stFormSubmitButton"] button { border-radius: 999px; transition: transform .18s var(--fm-ease), box-shadow .18s, border-color .18s; }
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(34,192,106,.25); border-color: var(--fm-accent-line); }
.stButton button:active, [data-testid="stFormSubmitButton"] button:active { transform: translateY(0) scale(.98); }
[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"], .stButton button[kind="primary"] {
    background: linear-gradient(90deg, var(--fm-accent), var(--fm-accent-2), var(--fm-accent)); background-size: 200% 100%;
    border: none; color: #06120c; font-weight: 600; box-shadow: 0 0 20px rgba(34,192,106,.35); }
[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover { animation: fm-shine 1.4s linear infinite; }
[data-testid="stButtonGroup"] button { transition: all .18s var(--fm-ease); }
[data-testid="stTabs"] [role="tab"] { transition: color .2s; }
[data-testid="stChatInput"] { border-radius: 16px; transition: box-shadow .25s; }
[data-testid="stChatInput"]:focus-within { box-shadow: 0 0 0 3px rgba(34,192,106,.30), 0 0 30px rgba(34,192,106,.15); }
[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stChatInput"] textarea { font-size: .95rem; }
[data-testid="stCaptionContainer"] { opacity: .8; }

div[role="dialog"] { border: 1px solid var(--fm-accent-line); border-radius: 20px !important;
                     box-shadow: var(--fm-glow), 0 30px 80px rgba(0,0,0,.55); animation: fm-rise .35s var(--fm-ease) both; }
div[role="dialog"] [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; transition: border-color .2s, background .2s; }
div[role="dialog"] [data-testid="stVerticalBlockBorderWrapper"]:hover { border-color: var(--fm-accent-line); background: var(--fm-accent-soft); }

@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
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
    ss.chat_id = history.new_id()


def save_chat():
    """Persist the current conversation to data/chats/ (local only)."""
    try:
        history.save(ss.chat_id, ss.messages, ss.mcq_round, ss.session.snapshot())
    except Exception as e:                       # history must never break the chat itself
        st.toast(f"Could not save chat history ({e})", icon=":material/warning:")


def open_chat(chat_id: str):
    doc = history.load(chat_id)
    new_session()
    ss.chat_id, ss.messages, ss.mcq_round = doc["id"], doc["messages"], doc["mcq_round"]
    ss.session.restore(doc["session"])


def ago(ts: float) -> str:
    import time
    d = time.time() - ts
    for unit, sec in (("day", 86400), ("hour", 3600), ("min", 60)):
        if d >= sec:
            n = int(d // sec)
            return f"{n} {unit}{'s' if n > 1 and unit != 'min' else ''} ago"
    return "just now"


@st.dialog("Chat history", width="large")
def history_dialog():
    chats = history.list_chats()
    if not chats:
        st.info("No saved chats yet. Every conversation is saved here automatically.", icon=":material/history:")
        return
    q = st.text_input("Search", placeholder="Search your chats…", label_visibility="collapsed",
                      icon=":material/search:")
    shown = [c for c in chats if not q or q.lower() in c["title"].lower()]
    st.caption(f"{len(shown)} of {len(chats)} chats · saved on this computer only")
    for c in shown:
        with st.container(border=True):
            t, o, d = st.columns([6, 1.3, 0.7], vertical_alignment="center")
            current = c["id"] == ss.get("chat_id")
            t.markdown(f"**{c['title']}**" + ("  `open now`" if current else "") +
                       f"  \n:gray[{ago(c['updated'])} · {c['n_user']} message{'s' if c['n_user'] != 1 else ''}]")
            if o.button("Open", key=f"open_{c['id']}", icon=":material/chat:", width="stretch", disabled=current):
                open_chat(c["id"])
                st.rerun()
            if d.button(":material/delete:", key=f"del_{c['id']}", help="Delete this chat", width="stretch"):
                history.delete(c["id"])
                if current:
                    new_session()
                st.rerun()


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
    elif before and not best["action_type"].startswith("shape_change"):   # substitutions only: keep the shape
        spec["after"], spec["note"] = before, SHORT.get(best["action_type"], "")
    return spec


def render_png(fig) -> bytes:
    import io
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


LEVEL_TEXT = {"high": "High confidence", "medium": "Medium confidence", "low": "Low confidence",
              "insufficient evidence": "Not enough evidence"}


def show_summary(v: dict):
    """Animated card: best option vs. making no change (same numbers as the options chart)."""
    acts, base = v["actions"], v["baseline"]
    if acts is None or not len(acts):
        return
    best = acts.iloc[0]
    p = float(best["model_p"]) if pd.notna(best.get("model_p", None)) else float(best["success_rate"])
    p0 = float(base.get("model_p", base.get("rate", 0.0)) or 0.0)
    lvl = str(best["confidence_level"])
    st.html(f"""
    <div class="fm-card">
      <div class="fm-card-head"><span class="fm-kicker">Best option</span>
        <span class="fm-pill fm-pill-{lvl.split()[0]}">{LEVEL_TEXT.get(lvl, lvl)}</span></div>
      <div class="fm-card-title">{SHORT.get(best["action_type"], best["action_type"])}</div>
      <div class="fm-bar-row"><span>This change</span><div class="fm-bar"><div class="fm-fill" style="width:{p * 100:.1f}%"></div></div><b>{p:.0%}</b></div>
      <div class="fm-bar-row"><span>No change</span><div class="fm-bar"><div class="fm-fill fm-fill-base" style="width:{p0 * 100:.1f}%"></div></div><b>{p0:.0%}</b></div>
      <div class="fm-card-foot">Chance of a better next 15 minutes · {int(best["n_improved"])}/{int(best["n_cases"])} similar past cases improved</div>
    </div>""")


def draw_figures(v: dict):
    # draw each figure ONCE and keep the PNG: Streamlit re-runs the whole page on every message,
    # and the PNGs are what the chat history stores
    if "png" not in v:
        figs = [formation_change_figure(v["before"], v["after"], v["note"]), options_figure(v["actions"], v["baseline"])]
        v["png"] = [render_png(f) for f in figs if f is not None]


def show_visuals(v: dict):
    draw_figures(v)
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
        draw_figures(reply["viz"])
    if out["kind"] == "mcq":
        ss.mcq_round += 1
        reply.update(mcq=out["questions"], ui=out["ui"], round=ss.mcq_round)
    return reply


def run_streaming(call):
    """Run a session call while streaming the LLM text into a placeholder (first words after a few seconds)."""
    ph = st.empty()
    ph.markdown('<div class="fm-typing"><span class="fm-dots"><i></i><i></i><i></i></span>'
                'Checking similar past matches…</div>', unsafe_allow_html=True)
    ss.session.on_text = lambda t: ph.markdown(t + ' <span class="fm-cursor"></span>', unsafe_allow_html=True)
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
    with st.form(f"mcq_form_{ss.chat_id}_{m['round']}", border=False):
        picks = {}

        def ask(q):
            values = [v for v, _ in q["options"]]
            labels = dict(q["options"])
            picks[q["key"]] = st.segmented_control(q["text"], values, default=values[-1],
                                                   format_func=lambda v, lb=labels: lb[v],
                                                   key=f"mcq_{ss.chat_id}_{m['round']}_{q['key']}")
        for q in m["mcq"]:
            if not q.get("extra"):
                ask(q)
        extra = [q for q in m["mcq"] if q.get("extra")]
        if extra:
            with st.expander(ui.get("more", "More match details (optional)"), icon=":material/tune:"):
                for q in extra:
                    ask(q)
        c1, c2, _ = st.columns([1.3, 1.2, 2])
        go = c1.form_submit_button(ui["submit"], type="primary", width="stretch")
        skip = c2.form_submit_button(ui["skip_all"], width="stretch")
    if go or skip:
        answers = {k: (v or "skip") for k, v in picks.items()} if go else {q["key"]: "skip" for q in m["mcq"]}
        chosen = [f"{q['text']} **{dict(q['options'])[answers[q['key']]]}**" for q in m["mcq"]
                  if answers[q["key"]] != "skip"]
        m["answered"] = " · ".join(chosen) if chosen else ui["skip_all"]
        with chat("assistant"):
            out = run_streaming(lambda: ss.session.answer_mcq(answers))
        ss.messages.append({"role": "assistant", **answer_reply(out)})
        save_chat()
        st.rerun()


def show_message(m: dict):
    st.markdown(m["content"])
    if m.get("mcq") is not None:
        show_mcq(m)
    if m.get("viz") is not None:
        show_summary(m["viz"])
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
      <div class="fm-pitch"></div>
      <div class="fm-logo"><img src="{BOT_IMG}" alt="FootballMind"></div>
      <div>
        <div class="fm-live"><i></i> Tactical assistant</div>
        <div class="fm-title">FootballMind</div>
        <div class="fm-sub">Evidence-based tactical assistant — what worked in similar professional matches</div>
      </div>
    </div>
    <div class="fm-chips">
      <span class="fm-chip"><b>{n_matches:,}</b> matches</span>
      <span class="fm-chip"><b>{n_cases:,}</b> past situations</span>
      <span class="fm-chip">Confidence vs <b>no change</b></span>
      <span class="fm-chip">English · বাংলা</span>
      <span class="fm-chip">Data: <b>StatsBomb</b> Open Data</span>
    </div>""")
with reset:
    if st.button("New chat", icon=":material/add_comment:", width="stretch"):
        new_session()
        st.rerun()
    if st.button("History", icon=":material/history:", width="stretch"):
        history_dialog()

for m in ss.messages:
    with chat(m["role"]):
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
    with chat("user"):
        st.markdown(text)
    with chat("assistant"):
        out = run_streaming(lambda: ss.session.turn(text))
    ss.messages.append({"role": "assistant", **answer_reply(out)})
    save_chat()
    st.rerun()
