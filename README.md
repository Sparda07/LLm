# FootballMind

An evidence-based tactical assistant for football coaches during live matches (undergraduate thesis prototype).

When a team is struggling, the coach asks what to change. The system does **not** invent tactics. It:

1. **Sees** the current match from broadcast video: computer vision → player positions → team shape
   (width, depth, compactness, defensive-line height).
2. **Retrieves** similar past situations from a case base built from StatsBomb open data
   (events + 360 freeze frames): *state before → intervention (formation change / substitutions) → outcome in the next 15 minutes*.
3. **Scores** each possible action statistically: P(action does better than making no change), using
   no-change control cases from similar situations as the baseline.
4. **Explains** the recommendation with an LLM (RAG), citing the retrieved cases.

## Pipeline

```
Broadcast video ──(Colab: YOLO + team classifier + pitch homography)──▶ team shape ─┐
Score, minute, formation (from the coach) ──────────────────────────────────────────┴─▶ ChromaDB similarity search
   ─▶ ranked actions + confidence vs. no-change baseline ─▶ LLM (Ollama, Qwen2.5-7B) ─▶ recommendation + reasons + evidence
```

## Layout

| Path | What it does |
|---|---|
| `scripts/01_download_statsbomb.py` | Downloads StatsBomb open data (9 men's competitions with 360 data, 351 matches) |
| `scripts/02_build_case_base.py` | Builds intervention cases and no-change control cases |
| `scripts/03_build_index.py` | Builds the ChromaDB vector index |
| `scripts/04_demo_query.py` | Retrieval + confidence demo (leave-one-match-out) |
| `scripts/05_ask_bot.py` | Command-line bot |
| `scripts/06_cv_features.py` | Team-shape features from the CV player positions |
| `scripts/07_evaluate.py` | Leave-one-match-out backtest: Brier, AUC, calibration, sanity tests |
| `scripts/08_evaluate_rag.py` | RAG evaluation: retrieval hit rate, context precision/recall, faithfulness, citation accuracy, relevance, instruction following, helpfulness, consistency, safety, task completion, latency, CV robustness |
| `scripts/09_cv_feature_eval.py` | CV team-shape feature error vs. SoccerNet-GSR ground truth (runs locally) |
| `notebooks/01_cv_pipeline_colab.ipynb` | CV pipeline on SoccerNet-GSR, with evaluation against ground truth (Google Colab, T4 GPU) |
| `src/features.py` | Team-shape features shared by the 360 and CV sides |
| `src/retrieval.py` | ChromaDB index and search |
| `src/confidence.py` | Beta-posterior confidence vs. the no-change baseline |
| `src/recommender.py`, `src/llm.py` | Recommendation pipeline, match outlook (comeback realism) and the LLM layer |
| `src/chat.py`, `src/pipeline.py` | Message parsing (English/Bangla), safety guard, one coach conversation (shared by app and evaluation) |
| `src/visuals.py` | Tactics-board formation change and options chart |
| `app.py` | Streamlit chat interface |

## Setup

```bash
conda create -n footballrag python=3.11 -y
conda activate footballrag
pip install -r requirements.txt

python scripts/01_download_statsbomb.py
python scripts/02_build_case_base.py
python scripts/03_build_index.py

# LLM (optional; without it the bot answers from a fixed template)
ollama pull qwen2.5:7b

streamlit run app.py
```

For the video side, run `notebooks/01_cv_pipeline_colab.ipynb` in Google Colab, then copy its `positions_v2/` output
to `data/cv/` and run `python scripts/06_cv_features.py`.

## Data and licences

- **StatsBomb Open Data**: free for non-commercial research, with attribution. Not stored in this repo.
- **SoccerNet**: the videos are under the SoccerNet NDA and are never stored or shared here. Each user must
  sign the NDA themselves at https://www.soccer-net.org/data.
