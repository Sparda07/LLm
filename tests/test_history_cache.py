"""list_chats() re-reads only chat files that changed since the last call (the sidebar calls it on every rerun)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import history  # noqa: E402


def test_list_chats_parses_only_changed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "CHAT_DIR", tmp_path)
    msgs = [{"role": "user", "content": "a"}]
    history.save("c1", msgs, 0, {})
    history.save("c2", msgs, 0, {})
    calls = []
    real = history._read_meta
    monkeypatch.setattr(history, "_read_meta", lambda p: calls.append(p.name) or real(p))
    assert len(history.list_chats()) == 2
    calls.clear()
    assert len(history.list_chats()) == 2
    assert calls == []
    history.save("c1", msgs + [{"role": "user", "content": "b"}], 0, {})
    rows = history.list_chats()
    assert calls == ["c1.json"]
    assert next(r for r in rows if r["id"] == "c1")["n_user"] == 2
    history.delete("c2")
    assert [r["id"] for r in history.list_chats()] == ["c1"]


def test_folder_argument_isolates_visitors(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "CHAT_DIR", tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    history.save("c1", [{"role": "user", "content": "mine"}], 0, {}, folder=a)
    assert [c["id"] for c in history.list_chats(folder=a)] == ["c1"]
    assert history.list_chats(folder=b) == []
    assert history.load("c1", folder=a)["title"] == "mine"
    history.delete("c1", folder=a)
    assert history.list_chats(folder=a) == []
