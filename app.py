"""FootballMind — chat interface for coaches.

Run:  streamlit run app.py

The coach just types the situation. Everything else happens in the backend (src/pipeline.py):
  safety guard -> parse message -> remember situation -> quick multiple-choice questions
  -> retrieve similar past cases -> statistical confidence + match outlook -> LLM explanation with citations.
The evaluation scripts use the same ChatSession, so what is evaluated is what the coach uses.
"""
import os
import re
import secrets
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import history  # noqa: E402
from budget import LlmBudget  # noqa: E402
import llm_backend  # noqa: E402
from llm import DEFAULT_MODEL  # noqa: E402
from pipeline import ChatSession  # noqa: E402
from retrieval import CaseIndex, load_cases  # noqa: E402
from visuals import SHORT, formation_change_figure, options_figure  # noqa: E402

st.set_page_config(page_title="FootballMind", page_icon="⚽", layout="centered", initial_sidebar_state="auto")

# Public online demo (FOOTBALLMIND_PUBLIC=1, set by scripts/13_deploy_space.py): every visitor gets their own chat
# folder (random id in the ?v= link; the Vercel page keeps it in the visitor's browser) and the shared Groq key
# is rationed. Over the limits the answer comes from the template: same evidence and numbers, plainer wording.
PUBLIC = os.environ.get("FOOTBALLMIND_PUBLIC") == "1"
PER_SESSION = int(os.environ.get("FOOTBALLMIND_LLM_PER_SESSION", "20"))


@st.cache_resource
def llm_budget() -> LlmBudget:
    """One budget for all visitors of this server."""
    return LlmBudget(int(os.environ.get("FOOTBALLMIND_LLM_PER_HOUR", "120")),
                     int(os.environ.get("FOOTBALLMIND_LLM_PER_DAY", "800")))


def visitor_folder() -> Path | None:
    if not PUBLIC:
        return None
    vid = st.query_params.get("v", "")
    if not re.fullmatch(r"[0-9a-f]{16}", vid):
        vid = secrets.token_hex(8)
        st.query_params["v"] = vid
    return history.CHAT_DIR / vid


BOT_AVATAR = ROOT / "assets" / "bot.svg"          # football + neural-network logo
BOT_IMG = "data:image/svg+xml;base64," + __import__("base64").b64encode(BOT_AVATAR.read_bytes()).decode()


def chat(role: str):
    """Chat bubble with the FootballMind logo for the assistant and a clean icon for the coach."""
    return st.chat_message(role, avatar=str(BOT_AVATAR) if role == "assistant" else ":material/sports:")

# ------------------------------------------------------------------ look & feel
# Purple on near-black, night-sky background. Figures use the same palette (src/visuals.py).
STARS = ",".join(f"radial-gradient(1.{w}px 1.{w}px at {x}px {y}px, rgba(255,255,255,.{o}) 50%, transparent 51%)"
                 for w, x, y, o in ((2, 40, 60, 8), (0, 130, 170, 6), (4, 210, 30, 9), (1, 90, 260, 5),
                                    (3, 300, 120, 7), (0, 380, 300, 4), (2, 17, 141, 5), (0, 251, 89, 7),
                                    (1, 163, 397, 6), (3, 457, 211, 8)))
STAR_SIZES = ", ".join(f"{n}px {n}px" for n in (233, 311, 373, 431, 523, 613, 197, 283, 419, 547))
st.html("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root { --fm-bg: #0b0912; --fm-panel: #15121f; --fm-panel-2: #1b1728; --fm-accent: #8b5cf6; --fm-accent-2: #c4b5fd;
        --fm-soft: rgba(139,92,246,.14); --fm-accent-line: rgba(167,139,250,.38); --fm-line: rgba(255,255,255,.08);
        --fm-card: rgba(255,255,255,.035); --fm-muted: rgba(236,232,246,.62);
        --fm-grad: linear-gradient(90deg, #a78bfa, #f0abfc);
        --fm-glow: 0 0 0 1px rgba(139,92,246,.28), 0 12px 40px rgba(139,92,246,.16);
        --fm-ease: cubic-bezier(.2,.8,.2,1); }
html, body, [class*="css"], .stMarkdown, .stChatMessage, button, input, textarea { font-family: "Inter", system-ui, sans-serif; }
h1, h2, h3, .fm-title, .fm-hero-title { font-family: "Space Grotesk", "Inter", sans-serif !important; letter-spacing: -.01em; }
#MainMenu, footer { display: none !important; }
header[data-testid="stHeader"], [data-testid="stAppViewContainer"], [data-testid="stBottom"] > div { background: transparent !important; }
.block-container { max-width: 880px; padding-top: 1.2rem; padding-bottom: 6rem; }

/* night sky: stars + slowly drifting purple nebula */
.stApp { background: STARS_LAYERS, radial-gradient(120% 70% at 50% 120%, #2a1650 0%, transparent 60%),
                     radial-gradient(90% 60% at 50% -20%, #1a1230 0%, #0b0912 60%) fixed;
         background-size: STAR_SIZE_LIST, 100% 100%, 100% 100%; background-color: #0b0912; }
.stApp::before { content: ""; position: fixed; inset: auto -10% -25% -10%; height: 70vh; z-index: 0; pointer-events: none;
  background: radial-gradient(40% 50% at 25% 60%, rgba(139,92,246,.20), transparent 70%),
              radial-gradient(35% 45% at 78% 50%, rgba(240,171,252,.10), transparent 70%);
  filter: blur(14px); animation: fm-aurora 20s ease-in-out infinite alternate; }

@keyframes fm-aurora { to { transform: translate3d(4%, -4%, 0) scale(1.08); } }
@keyframes fm-rise { from { opacity: 0; transform: translateY(12px) scale(.985); } to { opacity: 1; transform: none; } }
@keyframes fm-fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes fm-float { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-5px); } }
@keyframes fm-ring { 0% { box-shadow: 0 0 0 0 rgba(139,92,246,.55); } 70%, 100% { box-shadow: 0 0 0 14px rgba(139,92,246,0); } }
@keyframes fm-shine { from { background-position: 200% 0; } to { background-position: -200% 0; } }
@keyframes fm-grow { from { transform: scaleX(0); } }
@keyframes fm-dot { 0%, 80%, 100% { transform: translateY(0); opacity: .35; } 40% { transform: translateY(-5px); opacity: 1; } }
@keyframes fm-blink { 50% { opacity: 0; } }

/* sidebar */
[data-testid="stSidebar"] { background: rgba(13,10,22,.88) !important; border-right: 1px solid var(--fm-line); backdrop-filter: blur(14px); }
[data-testid="stSidebar"] .stButton button { transition: background .18s, color .18s, transform .18s var(--fm-ease); }
.fm-brand { display: flex; align-items: center; gap: 10px; margin: 2px 0 6px; }
.fm-brand img { width: 34px; height: 34px; border-radius: 11px; box-shadow: 0 0 18px rgba(139,92,246,.45); }
.fm-brand b { font-family: "Space Grotesk", sans-serif; font-size: 1.18rem; display: block; line-height: 1.1; }
.fm-brand span { font-size: .72rem; color: var(--fm-muted); }
.fm-side-label { font-size: .72rem; color: var(--fm-muted); margin: 14px 0 2px 4px; letter-spacing: .02em; }
[class*="st-key-row_"] { flex-wrap: nowrap !important; gap: 0 !important; align-items: center; border-radius: 10px; }
[class*="st-key-row_"]:hover { background: var(--fm-soft); }
[class*="st-key-chat_"] { flex: 1 1 auto !important; min-width: 0 !important; }
[class*="st-key-chat_"] button { width: 100%; justify-content: flex-start; padding: 6px 8px !important; min-height: 0;
                                  color: rgba(236,232,246,.80) !important; font-size: .87rem; }
[class*="st-key-chat_"] button > div, [class*="st-key-chat_"] button p { min-width: 0; overflow: hidden; white-space: nowrap;
                                  text-overflow: ellipsis; text-align: left; justify-content: flex-start; }
[class*="st-key-chat_"] button:hover { color: #fff !important; }
[class*="st-key-del_"] button { opacity: .35; padding: 4px 6px !important; min-height: 0; }
[class*="st-key-row_"]:hover [class*="st-key-del_"] button { opacity: .9; }
[class*="st-key-del_"] button:hover { color: #f9a8d4 !important; }
.fm-side-card { margin-top: 18px; padding: 12px 14px; border-radius: 14px; border: 1px solid var(--fm-accent-line);
                background: linear-gradient(135deg, rgba(139,92,246,.20), rgba(240,171,252,.06)); font-size: .78rem; line-height: 1.45; }
.fm-side-card b { color: var(--fm-accent-2); }

/* top bar */
.fm-top { display: flex; justify-content: center; margin-bottom: 8px; animation: fm-fade .5s both; }
.fm-model { display: inline-flex; align-items: center; gap: 8px; padding: 6px 8px 6px 6px; border-radius: 12px;
            border: 1px solid var(--fm-line); background: rgba(21,18,31,.8); font-size: .82rem; }
.fm-model i { width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center; font-style: normal;
              background: var(--fm-soft); color: var(--fm-accent-2); }
.fm-model em { font-style: normal; color: var(--fm-muted); }
.fm-model b { font-size: .7rem; font-weight: 600; padding: 2px 8px; border-radius: 7px; background: rgba(139,92,246,.28); color: #e9e2ff; }

/* welcome hero */
.fm-hero { text-align: center; padding: 6vh 0 18px; animation: fm-rise .6s var(--fm-ease) both; }
.fm-hero img { width: 62px; height: 62px; border-radius: 20px; animation: fm-float 3.4s ease-in-out infinite, fm-ring 2.8s ease-out 1s infinite; }
.fm-hero-title { font-size: clamp(1.8rem, 5vw, 2.7rem); font-weight: 700; margin: 18px 0 10px; line-height: 1.12; }
.fm-grad { background: var(--fm-grad); -webkit-background-clip: text; background-clip: text; color: transparent; }
.fm-hero p { color: var(--fm-muted); max-width: 600px; margin: 0 auto; line-height: 1.55; font-size: .98rem; }

/* composer card (welcome) */
.st-key-fm_composer { border: 1px solid var(--fm-accent-line); border-radius: 22px; padding: 12px 14px 14px;
                      background: linear-gradient(180deg, rgba(27,23,40,.92), rgba(18,15,28,.92)); box-shadow: var(--fm-glow);
                      animation: fm-rise .6s var(--fm-ease) .1s both; }
.st-key-fm_composer [data-testid="stChatInput"] { background: transparent !important; border: none !important; box-shadow: none !important; }
.st-key-fm_composer [data-testid="stChatInput"] > div { background: transparent !important; border: none !important; }
.st-key-fm_composer [data-testid="stChatInput"] textarea { font-size: 1rem; }
.st-key-fm_composer [data-testid="stChatInput"] { padding: 10px 2px 26px; }
.st-key-fm_chips { gap: 8px !important; }
.st-key-fm_chips .stButton button { border-radius: 12px; font-size: .84rem; padding: 4px 12px; min-height: 0;
                                    background: rgba(255,255,255,.04); border: 1px solid var(--fm-line); }
.st-key-fm_chips .stButton button:hover { border-color: var(--fm-accent-line); background: var(--fm-soft); color: #fff; }

/* feature cards (welcome) */
.fm-features { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 34px; text-align: center; }
.fm-feature { padding: 6px 8px; animation: fm-rise .6s var(--fm-ease) both; }
.fm-feature:nth-child(2) { animation-delay: .1s; } .fm-feature:nth-child(3) { animation-delay: .2s; }
.fm-feature .ic { width: 40px; height: 40px; margin: 0 auto 12px; border-radius: 12px; display: grid; place-items: center;
                  border: 1px solid var(--fm-accent-line); background: var(--fm-soft); }
.fm-feature .ic img { width: 20px; height: 20px; }
.fm-feature h4 { font-family: "Space Grotesk", sans-serif; font-size: 1.02rem; font-weight: 600; margin: 0 0 6px; padding: 0; }
.fm-feature p { font-size: .84rem; color: var(--fm-muted); line-height: 1.5; margin: 0; }
@media (max-width: 640px) { .fm-features { grid-template-columns: 1fr; gap: 10px; } .fm-hero { padding-top: 2vh; } }

/* chat bubbles */
div[data-testid="stChatMessage"] { border: 1px solid var(--fm-line); border-radius: 18px; padding: 14px 16px;
                                   background: rgba(21,18,31,.72); margin-bottom: 10px; backdrop-filter: blur(8px);
                                   animation: fm-rise .45s var(--fm-ease) both; transition: border-color .25s, box-shadow .25s; }
div[data-testid="stChatMessage"]:hover { border-color: var(--fm-accent-line); box-shadow: var(--fm-glow); }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, rgba(139,92,246,.22), rgba(240,171,252,.06)); border-color: var(--fm-accent-line); margin-left: 10%; }
[data-testid="stChatMessageAvatarCustom"] { border-radius: 10px; box-shadow: 0 0 16px rgba(139,92,246,.45); }
[data-testid="stChatMessageAvatarIcon"], [data-testid="stChatMessageAvatarUser"] {
    border-radius: 10px; background: rgba(255,255,255,.06) !important; border: 1px solid var(--fm-accent-line); color: var(--fm-accent-2); }
div[data-testid="stChatMessage"] p { line-height: 1.6; }

/* typing indicator + streaming cursor */
.fm-typing { display: inline-flex; align-items: center; gap: 10px; opacity: .85; font-size: .92rem; }
.fm-dots { display: inline-flex; gap: 4px; }
.fm-dots i { width: 7px; height: 7px; border-radius: 50%; background: var(--fm-accent-2); animation: fm-dot 1.2s infinite; }
.fm-dots i:nth-child(2) { animation-delay: .15s; } .fm-dots i:nth-child(3) { animation-delay: .3s; }
.fm-cursor { display: inline-block; width: .55em; height: 1.05em; vertical-align: -.15em; margin-left: 2px;
             background: var(--fm-accent-2); border-radius: 2px; animation: fm-blink 1s steps(1) infinite; }

/* recommendation summary card */
.fm-card { border: 1px solid var(--fm-accent-line); border-radius: 18px; padding: 14px 16px; margin: 6px 0 12px;
           box-shadow: var(--fm-glow); background: linear-gradient(135deg, rgba(139,92,246,.18), rgba(255,255,255,.02)); animation: fm-rise .55s var(--fm-ease) both; }
.fm-card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.fm-kicker { font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; opacity: .65; }
.fm-card-title { font-family: "Space Grotesk", "Inter", sans-serif; font-size: 1.2rem; font-weight: 600; margin: 4px 0 10px; }
.fm-pill { font-size: .72rem; font-weight: 600; padding: 3px 10px; border-radius: 999px; border: 1px solid currentColor; }
.fm-pill-high { color: #c4b5fd; } .fm-pill-medium { color: #f0b44a; } .fm-pill-low, .fm-pill-insufficient { color: #a39cb8; }
.fm-bar-row { display: grid; grid-template-columns: 100px 1fr 46px; align-items: center; gap: 10px; margin: 6px 0; font-size: .86rem; }
.fm-bar-row b { text-align: right; font-variant-numeric: tabular-nums; }
.fm-bar { height: 10px; border-radius: 999px; background: rgba(255,255,255,.07); overflow: hidden; }
.fm-fill { height: 100%; border-radius: 999px; transform-origin: left; animation: fm-grow 1.1s var(--fm-ease) .2s both;
           background: linear-gradient(90deg, #8b5cf6, #c084fc, #f0abfc); box-shadow: 0 0 12px rgba(139,92,246,.55); }
.fm-fill-base { background: rgba(255,255,255,.28); box-shadow: none; animation-delay: .35s; }
.fm-card-foot { font-size: .78rem; opacity: .7; margin-top: 8px; }

/* figures, expanders, forms, buttons, input */
[data-testid="stImage"] img { border-radius: 14px; border: 1px solid var(--fm-accent-line); animation: fm-rise .6s var(--fm-ease) both; }
[data-testid="stExpander"] details { border-radius: 14px; border: 1px solid var(--fm-line); transition: border-color .2s; }
[data-testid="stExpander"] details:hover { border-color: var(--fm-accent-line); }
[data-testid="stForm"] { border-radius: 18px; border: 1px solid var(--fm-accent-line); background: var(--fm-card);
                         padding: 6px 14px 14px; animation: fm-rise .5s var(--fm-ease) both; }
[data-testid="stForm"] label p { font-weight: 600; }
.stButton button, [data-testid="stFormSubmitButton"] button { transition: transform .18s var(--fm-ease), box-shadow .18s, border-color .18s, background .18s; }
.block-container .stButton button:hover, [data-testid="stFormSubmitButton"] button:hover { transform: translateY(-1px); box-shadow: 0 8px 24px rgba(139,92,246,.22); border-color: var(--fm-accent-line); }
.stButton button:active, [data-testid="stFormSubmitButton"] button:active { transform: translateY(0) scale(.98); }
[data-testid="stFormSubmitButton"] button { border-radius: 999px; }
[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"], .stButton button[kind="primary"] {
    background: linear-gradient(90deg, #7c3aed, #a78bfa, #7c3aed); background-size: 200% 100%;
    border: none; color: #fff; font-weight: 600; box-shadow: 0 0 20px rgba(139,92,246,.35); }
[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover, .stButton button[kind="primary"]:hover { animation: fm-shine 1.4s linear infinite; }
[data-testid="stChatInput"] { border-radius: 18px; transition: box-shadow .25s; }
[data-testid="stBottom"] [data-testid="stChatInput"] { background: rgba(21,18,31,.92); border: 1px solid var(--fm-accent-line); }
[data-testid="stChatInput"]:focus-within { box-shadow: 0 0 0 3px rgba(139,92,246,.30), 0 0 30px rgba(139,92,246,.15); }
[data-testid="stChatInput"] textarea { font-size: .95rem; }
[data-testid="stCaptionContainer"] { opacity: .8; }

@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
""".replace("STARS_LAYERS", STARS).replace("STAR_SIZE_LIST", STAR_SIZES))


@st.cache_resource
def index():
    return CaseIndex(ROOT / "data" / "chroma")


@st.cache_resource
def cases():
    return load_cases(ROOT / "data" / "processed" / "cases.csv")


WELCOME = ("Hi coach 👋 Tell me the situation — **minute, score, your formation and what's going wrong**. "
           "I'll ask a few quick questions and then show what worked in similar past matches.\n\n"
           "আপনি বাংলাতেও লিখতে পারেন।")
# example chips on the welcome screen: (icon, short label, full message sent on click)
CHIPS = [(":material/trending_down:", "Losing late, no chances", "70', losing 0-1, we play 4-3-3 and can't create chances"),
         (":material/translate:", "বাংলায় জিজ্ঞেস করুন", "৮০ মিনিট, ১-২ এ পিছিয়ে আছি, কী করব?"),
         (":material/bolt:", "They press us high", "55', 1-1, 4-2-3-1, they press us very high")]
PLACEHOLDER = "Describe the situation… / পরিস্থিতি লিখুন…"


def new_session():
    ss.messages = [{"role": "assistant", "content": WELCOME}]
    # 'auto': live-video team shape if configured, else minute + score refined by the quick questions
    ss.session = ChatSession(index(), cases(), DEFAULT_MODEL, feature_set="auto", cv_dir=ROOT / "data" / "cv",
                             ask_mcq=True)
    ss.mcq_round = 0
    ss.chat_id = history.new_id()
    ss.pop("pending", None)                     # text waiting for the old chat must not leak into this one
    ss.llm_ok = ss.session.use_llm              # LLM reachable at all (llm_gate may switch it off per answer)


def llm_gate():
    """Public demo: ration the shared LLM key before each answer."""
    if not PUBLIC or not ss.llm_ok:
        return
    allowed = ss.llm_used < PER_SESSION and llm_budget().take()
    ss.session.use_llm = allowed
    if allowed:
        ss.llm_used += 1
    else:
        st.toast("The demo's AI-writing quota is used up for now. Answers use the plain template "
                 "(same evidence and numbers).", icon=":material/hourglass_top:")


def save_chat():
    """Persist the current conversation to data/chats/ (local only)."""
    try:
        history.save(ss.chat_id, ss.messages, ss.mcq_round, ss.session.snapshot(), folder=ss.folder)
    except Exception as e:                       # history must never break the chat itself
        st.toast(f"Could not save chat history ({e})", icon=":material/warning:")


def open_chat(chat_id: str):
    doc = history.load(chat_id, folder=ss.folder)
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


ss = st.session_state
if "session" not in ss:
    ss.folder, ss.llm_used = visitor_folder(), 0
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
        llm_gate()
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
ICONS = {  # simple line icons for the feature cards
    "db": '<svg viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></svg>',
    "chart": '<svg viewBox="0 0 24 24"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
    "globe": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.7 3.8 5.7 3.8 9s-1.3 6.3-3.8 9c-2.5-2.7-3.8-5.7-3.8-9S9.5 5.7 12 3z"/></svg>',
}



def svg_uri(svg: str) -> str:
    import base64
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" fill="none" stroke="#c4b5fd" stroke-width="1.8" '
                      'stroke-linecap="round" stroke-linejoin="round" ')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def md_escape(text: str) -> str:
    """Chat titles are user text: show them literally (button labels render Markdown: links, images, colours)."""
    import re
    return re.sub(r"([\\`*_{}\[\]()#+\-.!:$~|<>])", r"\\\1", text)


def chat_groups(chats: list[dict]) -> list[tuple[str, list[dict]]]:
    """Today / Previous 7 days / Older, newest first (empty groups dropped)."""
    import time
    from datetime import datetime
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    groups = {"Today": [], "Previous 7 days": [], "Older": []}
    for c in chats:
        key = "Today" if c["updated"] >= today else "Previous 7 days" if c["updated"] >= time.time() - 7 * 86400 else "Older"
        groups[key].append(c)
    return [(k, v) for k, v in groups.items() if v]


def sidebar():
    with st.sidebar:
        st.html(f'<div class="fm-brand"><img src="{BOT_IMG}" alt=""><div><b>FootballMind</b>'
                f'<span>Tactical assistant</span></div></div>')
        if st.button("New chat", key="new_chat", icon=":material/edit_square:", type="primary", width="stretch"):
            new_session()
            st.rerun()
        q = st.text_input("Search chats", key="chat_search", placeholder="Search chats…",
                          label_visibility="collapsed", icon=":material/search:")
        chats = history.list_chats(folder=ss.folder)
        shown = [c for c in chats if not q or q.lower() in c["title"].lower()]
        if not chats:
            st.caption("Your chats will appear here.")
        elif not shown:
            st.caption("No chat matches your search.")
        for label, items in chat_groups(shown):
            st.html(f'<div class="fm-side-label">{label}</div>')
            for c in items:
                current = c["id"] == ss.chat_id
                n = c["n_user"]
                with st.container(horizontal=True, key=f"row_{c['id']}"):
                    if st.button(md_escape(c["title"]), key=f"chat_{c['id']}", type="tertiary", width="stretch",
                                 help=f"{ago(c['updated'])} · {n} message{'s' if n != 1 else ''}"):
                        if not current:
                            open_chat(c["id"])
                            st.rerun()
                    if st.button(":material/delete:", key=f"del_{c['id']}", type="tertiary", help="Delete this chat"):
                        history.delete(c["id"], folder=ss.folder)
                        if current:
                            new_session()
                        st.rerun()
        st.html(f"""<style>.st-key-row_{ss.chat_id} {{ background: var(--fm-soft); box-shadow: inset 2px 0 0 #a78bfa; }}
                    .st-key-chat_{ss.chat_id} button {{ color: #fff !important; }}</style>
          <div class="fm-side-card"><b>{n_matches:,}</b> professional matches · <b>{n_cases:,}</b> past situations<br>
          Data: StatsBomb Open Data. {'Your chats are private to your browser.' if PUBLIC else 'Chats are saved on this computer.'}</div>""")


def top_bar():
    model = DEFAULT_MODEL.split("/")[-1]
    via = "Groq" if llm_backend.BACKEND == "groq" else "Ollama"
    st.html(f'<div class="fm-top"><span class="fm-model"><i>⚡</i>FootballMind <em>{model} · {via}</em>'
            f'<b>Beta</b></span></div>')


def welcome() -> str | None:
    """Empty chat: hero, inline composer with example chips, feature cards. Returns submitted text."""
    st.html(f"""<div class="fm-hero"><img src="{BOT_IMG}" alt="">
      <div class="fm-hero-title">Welcome to <span class="fm-grad">FootballMind</span></div>
      <p>Tell me the situation — minute, score, your formation and what's going wrong. I'll ask a few quick
         questions, then show what worked in similar professional matches. আপনি বাংলাতেও লিখতে পারেন।</p></div>""")
    with st.container(key="fm_composer"):
        text = st.chat_input(PLACEHOLDER, key="composer")
        with st.container(horizontal=True, key="fm_chips"):
            for i, (icon, label, full) in enumerate(CHIPS):
                if st.button(label, key=f"chip_{i}", icon=icon, help=full):
                    text = full
    cards = [("db", f"{n_matches:,} professional matches", f"Every answer is grounded in {n_cases:,} real past situations, not invented tactics."),
             ("chart", "Confidence vs. no change", "Each option is scored against what happened when teams made no change at all."),
             ("globe", "English · বাংলা", "Describe the match in your own words, in either language.")]
    st.html('<div class="fm-features">' + "".join(
        f'<div class="fm-feature"><div class="ic"><img src="{svg_uri(ICONS[ic])}" alt=""></div><h4>{t}</h4><p>{d}</p></div>' for ic, t, d in cards)
        + "</div>")
    return text


def process(text: str):
    """One coach message: show it, stream the answer, store both."""
    ss.messages.append({"role": "user", "content": text})
    with chat("user"):
        st.markdown(text)
    llm_gate()
    with chat("assistant"):
        out = run_streaming(lambda: ss.session.turn(text))
    ss.messages.append({"role": "assistant", **answer_reply(out)})
    save_chat()
    st.rerun()


n_matches = cases()["match_id"].nunique()
n_cases = len(cases())
sidebar()
top_bar()

if len(ss.messages) == 1 and not ss.get("pending"):
    # text typed on the welcome screen is answered on the next run, in the chat view
    typed = welcome()
    if typed:
        ss.pending = typed
        st.rerun()
else:
    for m in ss.messages:
        if m["role"] == "assistant" and m["content"] == WELCOME:
            continue                              # the welcome screen already said this
        with chat(m["role"]):
            show_message(m)
    typed = st.chat_input(PLACEHOLDER, key="composer")
    pending = ss.pop("pending", None)
    if typed or pending:
        process(typed or pending)
