"""End-to-end recommendation: state -> retrieval -> statistical confidence -> evidence bundle.

The output of `recommend()` is everything the LLM is allowed to use. The LLM only phrases it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from confidence import rank_actions
from retrieval import CaseIndex

ACTION_TEXT = {
    "shape_change_attacking": "change formation to a more attacking shape",
    "shape_change_defensive": "change formation to a more defensive / controlling shape",
    "shape_change_neutral": "reorganise the formation (same attacking balance)",
    "subs_only_attacking": "make more attacking substitutions (e.g. a forward for a midfielder)",
    "subs_only_defensive": "make more defensive substitutions",
    "subs_only_neutral": "make like-for-like substitutions (fresh legs, same shape)",
}


@dataclass
class Recommendation:
    state: dict
    feature_set: str
    actions: pd.DataFrame            # ranked action types with confidence
    baseline: dict                   # no-change success rate in similar situations
    evidence: pd.DataFrame           # retrieved intervention cases (nearest first)
    controls: pd.DataFrame           # retrieved no-change cases
    notes: list[str] = field(default_factory=list)

    @property
    def best(self) -> dict | None:
        ok = self.actions[self.actions["confidence_level"] != "insufficient evidence"] if len(self.actions) else self.actions
        if not len(ok):
            return None
        return ok.iloc[0].to_dict()


def game_state(goals_for: int, goals_against: int) -> str:
    return "losing" if goals_for < goals_against else ("drawing" if goals_for == goals_against else "winning")


def _stratified(index, state, feature_set, k_per_action, exclude_match, minute_window):
    """k nearest cases PER action type, so rare actions (formation changes) get the same chance
    to show evidence as the very common like-for-like substitutions."""
    parts = [index.search(state, feature_set, k=k_per_action, controls=False, exclude_match=exclude_match,
                          minute_window=minute_window, action_type=a) for a in ACTION_TEXT]
    parts = [p for p in parts if len(p)]
    iv = pd.concat(parts, ignore_index=True).sort_values("distance").reset_index(drop=True) if parts else pd.DataFrame()
    ctrl = index.search(state, feature_set, k=2 * k_per_action, controls=True, exclude_match=exclude_match,
                        minute_window=minute_window)
    return iv, ctrl


def recommend(index: CaseIndex, state: dict, feature_set: str = "full", k_per_action: int = 15,
              exclude_match: int | None = None) -> Recommendation:
    state = dict(state)
    state.setdefault("goal_diff", state["goals_for"] - state["goals_against"])
    state.setdefault("game_state", game_state(state["goals_for"], state["goals_against"]))
    notes = []
    iv, ctrl = _stratified(index, state, feature_set, k_per_action, exclude_match, 15)
    if len(ctrl) < 10:   # too few with strict filters -> relax the minute window
        notes.append("Few similar cases in this minute range; widened the time window.")
        iv, ctrl = _stratified(index, state, feature_set, k_per_action, exclude_match, None)
    actions, baseline = rank_actions(iv, ctrl)
    if len(actions):
        actions["action_text"] = actions["action_type"].map(ACTION_TEXT).fillna(actions["action_type"])
    return Recommendation(state, feature_set, actions, baseline, iv, ctrl, notes)
