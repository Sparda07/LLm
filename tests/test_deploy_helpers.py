"""Helpers of scripts/13_deploy_space.py that wire the Vercel page to the Hugging Face Space."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("space", ROOT / "scripts" / "13_deploy_space.py")
space = importlib.util.module_from_spec(spec)
spec.loader.exec_module(space)          # must not need huggingface_hub just to import


def test_space_url():
    assert space.space_url("Sparda07", "footballmind") == "https://sparda07-footballmind.hf.space"
    assert space.space_url("a.b_c", "Foot_Ball") == "https://a-b-c-foot-ball.hf.space"


def test_write_web_config(tmp_path):
    out = tmp_path / "config.js"
    space.write_web_config("https://u-footballmind.hf.space", out)
    assert out.read_text(encoding="utf-8") == 'window.FOOTBALLMIND_APP_URL = "https://u-footballmind.hf.space";\n'


def test_web_page_uses_config():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert '<script src="config.js"></script>' in html
    assert 'createElement("iframe")' in html
    # *.streamlit.app: frame the inner app path (the embed=true wrapper shrinks the app to ~150 px);
    # the wake-up link goes to the normal address, where Streamlit shows its "get this app back up" button
    assert '"/~/+/?v=" + id' in html and 'base + "/?v=" + id' in html
