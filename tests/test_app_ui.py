"""UI flow of app.py with Streamlit's AppTest: welcome screen, example chips, sidebar chat history."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import history  # noqa: E402
import llm_backend  # noqa: E402

APP = str(ROOT / "app.py")
FIRST_EXAMPLE = "70', losing 0-1, we play 4-3-3 and can't create chances"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "CHAT_DIR", tmp_path)          # never touch the real chat history
    monkeypatch.setattr(llm_backend, "available", lambda: False)  # template answers, no LLM server needed


def run_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def html_text(at) -> str:
    return " ".join(getattr(e.proto, "body", "") for e in at.get("html"))


def saved_chat(text="70', losing 0-1, 4-3-3") -> str:
    cid = history.new_id()
    history.save(cid, [{"role": "assistant", "content": "hi"}, {"role": "user", "content": text},
                       {"role": "assistant", "content": "ok"}], 0, {})
    return cid


def test_welcome_screen_renders():
    at = run_app()
    assert at.sidebar.button(key="new_chat")
    assert len(at.chat_input) == 1
    assert "Welcome to" in html_text(at)


def test_chip_sends_example():
    at = run_app()
    at.button(key="chip_0").click().run()
    assert not at.exception, at.exception
    assert at.session_state["messages"][1] == {"role": "user", "content": FIRST_EXAMPLE}
    assert "Welcome to" not in html_text(at)


def test_sidebar_lists_and_opens_chat():
    cid = saved_chat()
    at = run_app()
    at.sidebar.button(key=f"chat_{cid}").click().run()
    assert not at.exception, at.exception
    assert at.session_state["chat_id"] == cid


def test_delete_current_chat_starts_new():
    cid = saved_chat()
    at = run_app()
    at.sidebar.button(key=f"chat_{cid}").click().run()
    at.sidebar.button(key=f"del_{cid}").click().run()
    assert not at.exception, at.exception
    assert not (history.CHAT_DIR / f"{cid}.json").exists()
    assert at.session_state["chat_id"] != cid


def test_chat_title_markdown_is_escaped():
    title = "![x](https://example.invalid/p.png) :red[hi]"
    cid = saved_chat(title)
    at = run_app()
    label = at.sidebar.button(key=f"chat_{cid}").label
    assert label.startswith(r"\!\[x\]\(")             # every Markdown character escaped ...
    assert label.replace("\\", "") == title               # ... and the text itself kept as typed


def test_stale_pending_text_not_sent_into_opened_chat():
    cid = saved_chat()
    at = run_app()
    at.session_state["pending"] = "stray text"
    at.sidebar.button(key=f"chat_{cid}").click().run()
    assert not at.exception, at.exception
    assert [m["content"] for m in at.session_state["messages"]] == ["hi", "70', losing 0-1, 4-3-3", "ok"]


# ------------------------------------------------------------------ public demo mode
VISITOR_A, VISITOR_B = "a" * 16, "b" * 16


def test_public_mode_gives_each_visitor_their_own_chats(monkeypatch):
    monkeypatch.setenv("FOOTBALLMIND_PUBLIC", "1")
    cid = history.new_id()
    history.save(cid, [{"role": "user", "content": "visitor A's chat"}], 0, {}, folder=history.CHAT_DIR / VISITOR_A)
    at = AppTest.from_file(APP, default_timeout=180)
    at.query_params["v"] = VISITOR_B
    at.run()
    assert not at.exception, at.exception
    assert not [b for b in at.sidebar.button if b.key == f"chat_{cid}"]
    at = AppTest.from_file(APP, default_timeout=180)
    at.query_params["v"] = VISITOR_A
    at.run()
    assert at.sidebar.button(key=f"chat_{cid}")


def test_public_mode_assigns_a_visitor_id(monkeypatch):
    monkeypatch.setenv("FOOTBALLMIND_PUBLIC", "1")
    at = run_app()
    vid = at.query_params["v"]
    vid = vid[0] if isinstance(vid, list) else vid
    assert len(vid) == 16 and all(ch in "0123456789abcdef" for ch in vid)


def test_public_mode_over_quota_answers_without_llm(monkeypatch):
    monkeypatch.setenv("FOOTBALLMIND_PUBLIC", "1")
    monkeypatch.setenv("FOOTBALLMIND_LLM_PER_SESSION", "0")
    monkeypatch.setattr(llm_backend, "available", lambda: True)
    calls = []
    monkeypatch.setattr(llm_backend, "complete", lambda *a, **k: calls.append(1) or "x")
    at = run_app()
    at.button(key="chip_0").click().run()
    assert not at.exception, at.exception
    assert at.session_state["session"].use_llm is False
    assert calls == []
