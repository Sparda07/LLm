"""Chat history: every conversation is saved as one JSON file in data/chats/ (local only, never pushed —
data/ is git-ignored). The app lists them, opens them again and lets the coach continue where they stopped.

Saved per chat: the messages exactly as shown (text, quick questions, figures as PNG, evidence table),
the quick-question round, and the session state (situation, language, answers, follow-up thread) so the
recommendation can be rebuilt when the chat is continued.
"""
from __future__ import annotations

import base64
import json
import time
from datetime import datetime
from io import StringIO
from pathlib import Path

import pandas as pd

import os

# FOOTBALLMIND_CHAT_DIR: a separate folder for a shared copy of the app (so other people's chats
# do not mix with your own history)
CHAT_DIR = Path(os.environ.get("FOOTBALLMIND_CHAT_DIR") or Path(__file__).resolve().parents[1] / "data" / "chats")


def new_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


# ---------------------------------------------------------------- (de)serialising one message
def _df_out(df):
    return None if df is None else json.loads(df.to_json(orient="records", force_ascii=False))


def _df_in(rows):
    return None if rows is None else pd.read_json(StringIO(json.dumps(rows)), orient="records")


def _msg_out(m: dict) -> dict:
    out = {k: v for k, v in m.items() if k not in ("evidence", "viz")}
    if m.get("evidence") is not None:
        out["evidence"] = _df_out(m["evidence"])
    if m.get("viz") is not None:
        v = m["viz"]
        out["viz"] = {"actions": _df_out(v.get("actions")),
                      "baseline": {k: float(x) for k, x in (v.get("baseline") or {}).items()},
                      "before": v.get("before"), "after": v.get("after"), "note": v.get("note"),
                      "png": [base64.b64encode(p).decode() for p in v.get("png", [])]}
    return out


def _msg_in(m: dict) -> dict:
    out = dict(m)
    if m.get("evidence") is not None:
        out["evidence"] = _df_in(m["evidence"])
    if m.get("viz") is not None:
        v = dict(m["viz"])
        v["actions"] = _df_in(v["actions"])
        v["png"] = [base64.b64decode(p) for p in v.get("png", [])]
        out["viz"] = v
    return out


# ---------------------------------------------------------------- files
def title_of(messages: list[dict]) -> str:
    first = next((m["content"] for m in messages if m["role"] == "user"), "New chat")
    return first if len(first) <= 60 else first[:57] + "…"


def _dir(folder: Path | None) -> Path:
    """`folder`: a visitor's own sub-folder in the public demo; default CHAT_DIR."""
    return Path(folder) if folder is not None else CHAT_DIR


def save(chat_id: str, messages: list[dict], mcq_round: int, session_state: dict, folder: Path | None = None) -> None:
    """Write the chat (only once the coach has said something)."""
    if not any(m["role"] == "user" for m in messages):
        return
    d = _dir(folder)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{chat_id}.json"
    created = json.loads(path.read_text(encoding="utf-8"))["created"] if path.exists() else time.time()
    doc = {"id": chat_id, "title": title_of(messages), "created": created, "updated": time.time(),
           "mcq_round": mcq_round, "session": session_state, "messages": [_msg_out(m) for m in messages]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)                    # atomic: a crash never leaves a half-written chat


def load(chat_id: str, folder: Path | None = None) -> dict:
    doc = json.loads((_dir(folder) / f"{chat_id}.json").read_text(encoding="utf-8"))
    doc["messages"] = [_msg_in(m) for m in doc["messages"]]
    return doc


_META: dict[str, tuple[int, int, dict]] = {}     # file path -> (mtime_ns, size, listing row)


def _read_meta(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {"id": d["id"], "title": d["title"], "updated": d["updated"],
            "n_user": sum(m["role"] == "user" for m in d["messages"])}


def list_chats(folder: Path | None = None) -> list[dict]:
    """Newest first: id, title, updated time, number of coach messages.
    Called on every rerun (sidebar): only files that changed since the last call are parsed again."""
    d = _dir(folder)
    out, seen = [], set()
    for p in d.glob("*.json") if d.exists() else []:
        try:
            st = p.stat()
            key = str(p)
            seen.add(key)
            hit = _META.get(key)
            if hit is None or hit[:2] != (st.st_mtime_ns, st.st_size):
                _META[key] = (st.st_mtime_ns, st.st_size, _read_meta(p))
            out.append(_META[key][2])
        except (OSError, json.JSONDecodeError):
            continue
    for key in [k for k in _META if Path(k).parent == d and k not in seen]:   # deleted files of this folder
        _META.pop(key, None)
    return sorted(out, key=lambda c: c["updated"], reverse=True)


def delete(chat_id: str, folder: Path | None = None) -> None:
    (_dir(folder) / f"{chat_id}.json").unlink(missing_ok=True)
