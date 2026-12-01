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
    outlook: dict = field(default_factory=dict)   # how realistic a comeback is (final results of similar states)

    @property
    def best(self) -> dict | None:
        ok = self.actions[self.actions["confidence_level"] != "insufficient evidence"] if len(self.actions) else self.actions
        if not len(ok):
            return None
        return ok.iloc[0].to_dict()


MIN_OUTLOOK_CASES = 10


def match_outlook(cases: pd.DataFrame | None, state: dict, minute_window: int = 10) -> dict:
    """Realism check from FINAL results: of past teams with the same goal difference at about this minute,
    how many ended with a draw or better / a win? One row per team-match, so a match is not counted twice."""
    if cases is None:
        return {}
    gd, m = int(state["goal_diff"]), int(state["minute"])
    same = cases[(cases["goal_diff"] == gd) & (cases["minute"].between(m - minute_window, m + minute_window))]
    widened = False
    if len(same) < MIN_OUTLOOK_CASES:      # very unusual score: widen to the band (e.g. 'behind by 3+')
        band = max(-3, min(3, gd))
        same = cases[(cases["goal_diff"].clip(-3, 3) == band) & (cases["minute"] >= m - minute_window)]
        widened = True
    same = same.drop_duplicates(["match_id", "team"])
    n = len(same)
    if n == 0:
        return {"n": 0, "goal_diff": gd, "minute": m}
    final_gd = same["final_goals_for"] - same["final_goals_against"]
    return {"n": n, "goal_diff": gd, "minute": m, "widened": widened,
            "avoid_defeat": int((final_gd >= 0).sum()), "won": int((final_gd > 0).sum()),
            "reduced_gap": int((final_gd > same["goal_diff"]).sum()),   # vs each team's OWN score at that time
            "p_avoid_defeat": float((final_gd >= 0).mean()), "p_win": float((final_gd > 0).mean())}


def game_state(goals_for: int, goals_against: int) -> str:
    return "losing" if goals_for < goals_against else ("drawing" if goals_for == goals_against else "winning")


N_CONTROLS = 100   # no-change cases for the baseline (larger = more stable baseline; tested 30/60/100)


def _stratified(index, state, feature_set, k_per_action, exclude_match, minute_window):
    """k nearest cases PER action type, so rare actions (formation changes) get the same chance
    to show evidence as the very common like-for-like substitutions."""
    parts = [index.search(state, feature_set, k=k_per_action, controls=False, exclude_match=exclude_match,
                          minute_window=minute_window, action_type=a) for a in ACTION_TEXT]
    parts = [p for p in parts if len(p)]
    iv = pd.concat(parts, ignore_index=True).sort_values("distance").reset_index(drop=True) if parts else pd.DataFrame()
    ctrl = index.search(state, feature_set, k=N_CONTROLS, controls=True, exclude_match=exclude_match,
                        minute_window=minute_window)
    return iv, ctrl


def choose_feature_set(state: dict) -> str:
    """Live use: team shape from video available -> 'cv' (360 matches); otherwise 'context' (all matches)."""
    return "cv" if any(state.get(f"all_{k}") is not None for k in
                       ("width", "depth", "centroid_x", "compactness", "line_height")) else "context"


def recommend(index: CaseIndex, state: dict, feature_set: str = "full", k_per_action: int = 30,
              exclude_match: int | None = None, cases: pd.DataFrame | None = None) -> Recommendation:
    if feature_set == "auto":
        feature_set = choose_feature_set(state)
    if cases is not None and getattr(index, "cases", None) is None:
        index.attach_cases(cases)          # enables the fast in-memory 'context' search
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
    if len(iv) and (iv["goal_diff"] != state["goal_diff"]).any():
        notes.append(f"Few past matches had exactly this score difference; compared with teams in the same band "
                     f"({'3 or more goals behind' if state['goal_diff'] <= -3 else '3 or more goals ahead' if state['goal_diff'] >= 3 else 'same goal difference'}).")
    pool = cases if cases is None or exclude_match is None else cases[cases["match_id"] != exclude_match]
    outlook = match_outlook(pool, state)
    return Recommendation(state, feature_set, actions, baseline, iv, ctrl, notes, outlook)
