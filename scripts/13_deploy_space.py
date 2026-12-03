"""Publish the online demo to a Hugging Face Space (Docker).

What is uploaded: the app code, the case table (StatsBomb open data, derived), the retrieval scalers and
the trained uplift models (~15 MB). NOT uploaded: raw data, ChromaDB, evaluation files and anything from
data/cv (SoccerNet video material is under NDA and must never be published).

One-time setup, in your own terminal (the tokens never go into the code or the chat):
    1. hf auth login                      (Hugging Face token with WRITE access)
    2. set GROQ_API_KEY=gsk_...           (PowerShell: $env:GROQ_API_KEY = "gsk_...")
Then:
    python scripts/13_deploy_space.py [--name footballmind] [--private]

The Groq key is stored as a Space *secret* (encrypted, not visible in the Space files).
Re-running the script updates the same Space.

The Space runs in public-demo mode (FOOTBALLMIND_PUBLIC=1): each visitor has their own chats and the Groq key
is rationed. The script also writes the Space address into web/config.js, the page deployed to Vercel
(see web/README.md).
"""
import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_CONFIG = ROOT / "web" / "config.js"
FILES = {                                     # Space path -> local path
    "app.py": ROOT / "app.py",
    ".streamlit/config.toml": ROOT / ".streamlit" / "config.toml",
    "Dockerfile": ROOT / "deploy" / "Dockerfile",
    "requirements.txt": ROOT / "deploy" / "requirements.txt",
    "README.md": ROOT / "deploy" / "README_space.md",
    "data/processed/cases.csv": ROOT / "data" / "processed" / "cases.csv",
    "data/chroma/scalers.json": ROOT / "data" / "chroma" / "scalers.json",
    "data/models/uplift_live.joblib": ROOT / "data" / "models" / "uplift_live.joblib",
    "data/models/uplift.joblib": ROOT / "data" / "models" / "uplift.joblib",
}
DIRS = {"src": ROOT / "src", "assets": ROOT / "assets"}


# same family as the thesis model (Qwen2.5) first; checked against Groq's live list on 2026-12-02
PREFERRED = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def pick_groq_model(key: str) -> str:
    """Check the key works and choose a model that Groq currently serves (GROQ_MODEL overrides)."""
    import json
    import urllib.request
    req = urllib.request.Request("https://api.groq.com/openai/v1/models",
                                 headers={"Authorization": f"Bearer {key}", "User-Agent": "FootballMind/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            live = [m["id"] for m in json.loads(r.read())["data"]]
    except Exception as e:
        sys.exit(f"The Groq key did not work ({e}). Create one at https://console.groq.com/keys")
    wanted = os.environ.get("GROQ_MODEL")
    for m in ([wanted] if wanted else []) + PREFERRED:
        if m in live:
            return m
    sys.exit(f"None of the preferred models is served by Groq now. Available: {live}\n"
             f"Set one with: $env:GROQ_MODEL = '<model id>'")


def space_url(user: str, name: str) -> str:
    """Direct address of a Space's app (what the Vercel page embeds)."""
    return "https://" + re.sub(r"[^a-z0-9-]", "-", f"{user}-{name}".lower()) + ".hf.space"


def write_web_config(url: str, path: Path = WEB_CONFIG) -> None:
    path.write_text(f'window.FOOTBALLMIND_APP_URL = "{url}";\n', encoding="utf-8")


def stage(folder: Path) -> Path:
    """Copy exactly the files the Space needs into `folder`."""
    for dst, src in FILES.items():
        (folder / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, folder / dst)
    for dst, src in DIRS.items():
        shutil.copytree(src, folder / dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    data = [p.relative_to(folder).as_posix() for p in (folder / "data").rglob("*") if p.is_file()]
    assert not any(p.startswith("data/cv") for p in data), "data/cv (SoccerNet, NDA) must never be uploaded"
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="footballmind")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--stage-only", metavar="DIR", help="only copy the Space files into DIR (local test, no upload)")
    args = ap.parse_args()
    if args.stage_only:
        stage(Path(args.stage_only))
        print(f"staged in {args.stage_only}")
        return

    from huggingface_hub import HfApi            # only needed for the upload:  pip install huggingface_hub
    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        sys.exit("Not logged in to Hugging Face. Run:  hf auth login   (token with WRITE access)")
    repo_id = f"{user}/{args.name}"

    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp))
        size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6
        print(f"uploading {size:.1f} MB to https://huggingface.co/spaces/{repo_id} ...")

        api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
        api.add_space_variable(repo_id, "FOOTBALLMIND_PUBLIC", "1")
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if key:
            model = pick_groq_model(key)
            api.add_space_secret(repo_id, "GROQ_API_KEY", key)
            api.add_space_variable(repo_id, "GROQ_MODEL", model)
            print(f"Groq key stored as a Space secret; model: {model}")
        else:
            print("WARNING: GROQ_API_KEY not set -> the demo runs without the language model (template answers)")
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(folder),
                          commit_message="Update FootballMind demo", delete_patterns=["src/*", "assets/*"])
    url = space_url(user, args.name)
    write_web_config(url)
    print(f"\ndone. The Space builds for ~3-5 minutes, then it is live at:\n  https://huggingface.co/spaces/{repo_id}"
          f"\n  app address: {url}\n\nweb/config.js now points to it. Next: deploy web/ to Vercel (see web/README.md).")


if __name__ == "__main__":
    main()
