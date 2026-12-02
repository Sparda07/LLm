---
title: FootballMind
emoji: ⚽
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Evidence-based tactical assistant for football coaches
---

# FootballMind — online demo

A coach describes the match situation (minute, score, formation, what is going wrong) in English or
Bangla. FootballMind retrieves similar situations from 2,651 professional matches, estimates how often
each tactical change improved the next 15 minutes compared with making no change, and explains the
evidence with citations.

- Retrieval + statistical confidence + gradient-boosted uplift model decide the numbers.
- The language model (Groq API in this demo; local Qwen2.5-7B via Ollama in the thesis setup) only explains them.
- Chats in this demo are stored on the Space and visible to every visitor; they reset when the Space restarts.

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data) (event and lineup data, used under the
StatsBomb open data licence). No video data is included in this demo.

Code: https://github.com/Sparda07/LLm — part of a thesis project.
