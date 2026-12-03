"""Which LLM server answers: local Ollama (default, the thesis setup) or Groq's hosted API (the online demo).

    GROQ_API_KEY set   -> Groq, OpenAI-compatible API (fast; used on Hugging Face Spaces, key stored as a Space secret)
    otherwise          -> Ollama on localhost:11434 (the laptop setup used in the evaluation)

Both are called with the same messages, temperature 0 and a fixed seed, so the rest of the system does not
care which one runs. Only the standard library is used (no extra dependency).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
BACKEND = "groq" if GROQ_KEY else "ollama"
DEFAULT_MODEL = (os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b") if BACKEND == "groq"
                 else os.environ.get("FOOTBALLMIND_MODEL", "qwen2.5:7b"))


def available() -> bool:
    if BACKEND == "groq":
        return True
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False


def complete(messages: list[dict], model: str = DEFAULT_MODEL, max_tokens: int = 350, on_text=None,
             json_mode: bool = False, timeout: int = 400) -> str:
    """One chat completion. on_text(text_so_far) streams the answer token by token."""
    if BACKEND == "groq":
        return _groq(messages, model, max_tokens, on_text, json_mode, timeout)
    return _ollama(messages, model, max_tokens, on_text, json_mode, timeout)


# ---------------------------------------------------------------- Ollama (local)
def _ollama(messages, model, max_tokens, on_text, json_mode, timeout):
    body = {"model": model, "messages": messages, "stream": on_text is not None,
            # keep the model in memory between questions (default unloads after 5 min -> slow first answer)
            "keep_alive": "60m",
            # temperature 0 + seed: same evidence -> same answer; repeat_penalty: a 7B model can loop on one word
            "options": {"temperature": 0, "seed": 42, "repeat_penalty": 1.15, "num_ctx": 4096,
                        "num_predict": max_tokens}}
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if on_text is None:
                return json.loads(r.read())["message"]["content"]
            text = ""
            for line in r:                         # Ollama streams one JSON object per line
                if not line.strip():
                    continue
                chunk = json.loads(line)
                text += chunk.get("message", {}).get("content", "")
                on_text(text)
                if chunk.get("done"):
                    break
            return text
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError(f"Ollama is running but model '{model}' is not downloaded. "
                               f"Run: ollama pull {model}") from e
        raise


# ---------------------------------------------------------------- Groq (online demo)
def _groq(messages, model, max_tokens, on_text, json_mode, timeout):
    body = {"model": model, "messages": messages, "temperature": 0, "seed": 42, "max_tokens": max_tokens,
            "stream": on_text is not None}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    # reasoning models: answer directly (no hidden "thinking" that would use up the token budget)
    if "qwen3" in model:
        body["reasoning_effort"] = "none"
    elif "gpt-oss" in model:
        body.update(reasoning_effort="low", include_reasoning=False, max_tokens=max_tokens + 400)
    req = urllib.request.Request(GROQ_URL, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {GROQ_KEY}", "User-Agent": "FootballMind/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if on_text is None:
                return json.loads(r.read())["choices"][0]["message"]["content"]
            text = ""
            for raw in r:                          # server-sent events: "data: {...}" lines, ends with [DONE]
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content") or ""
                if delta:
                    text += delta
                    on_text(text)
            return text
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Groq API error {e.code}: {detail}") from e
