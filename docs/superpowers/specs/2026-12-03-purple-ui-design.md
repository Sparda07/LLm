# Purple/dark UI redesign — short design

**Intent.** Make the coach chat feel smoother and more like a modern AI-chat product. Reference: a dark
"AI assistant" layout (Pinterest pin 841891724128428804): left sidebar with logo, search and recent chats;
centred welcome hero with gradient title; large input card with chip buttons; three feature cards; night-sky
background. Colours: purple + dark instead of the current green.

**Goals**
- Sidebar: logo, "New chat", search, recent chats (open / delete), small data card at the bottom. Replaces the
  History dialog.
- Empty chat = welcome screen: logo, "Welcome to FootballMind" (purple gradient), one-line intro, inline input,
  example chips (one click sends), three feature cards (matches, confidence vs no change, English · বাংলা).
- After the first message: normal chat with the input pinned at the bottom.
- Purple palette everywhere: CSS, Streamlit theme, bot logo, tactics board and options chart.
- Night-sky background (stars + soft purple nebula), respecting `prefers-reduced-motion`.

**Non-goals.** No change to the backend (retrieval, confidence, uplift, LLM, MCQ flow, history file format).
No new dependencies.

**Constraints.** Must keep working with both deploy scripts (Streamlit Cloud `demo` branch and HF Space,
Streamlit 1.67 pinned online; 1.51 locally). Phone width must still work (Streamlit collapses the sidebar).

**Approaches**
1. *Restyle in Streamlit (picked).* Native `st.sidebar` + CSS + inline `st.chat_input` on the welcome screen.
   Keeps deploys and all logic; layout approximates the reference closely.
2. *Custom React/Next frontend + FastAPI.* Pixel-close to the reference, but several times the work and breaks
   the existing Streamlit deploy path. Not worth it for a thesis prototype.

**Palette (builder's call).** bg `#0b0912`, panel `#15121f`, line `rgba(255,255,255,.08)`, accent violet
`#8b5cf6`, light `#c4b5fd`, gradient `#a78bfa → #f0abfc`. Tactics board: dark violet board `#1c1630` with
lavender lines (no green grass). Confidence colours: high `#a78bfa`, medium `#f0b44a`, low/insufficient greys.
