"""Build the ChromaDB vector index from data/processed/cases.csv.

Usage:  python scripts/03_build_index.py
Output: data/chroma/  (persistent vector DB + scalers.json)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retrieval import CaseIndex, load_cases  # noqa: E402

df = load_cases(ROOT / "data" / "processed" / "cases.csv")
idx = CaseIndex(ROOT / "data" / "chroma")
idx.build(df)
for name in ("full", "cv", "context"):
    print(name, "collection:", idx.client.get_collection(f"cases_{name}").count(), "cases")
