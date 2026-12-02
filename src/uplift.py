"""Uplift model: P(improve | situation, action) learned from all past cases (gradient boosting).

The retrieval statistics answer "how often did this change work in the k most similar situations".
They separate easy from hard situations well, but they hardly separate the changes from each other
(backtest: action-specific AUC 0.650 vs. situation-only 0.651). A supervised model sees all 22k cases
at once and can learn which change works in which kind of situation.

S-learner: one classifier with the action as an input feature. For a new situation we predict the
probability of improving for every possible action AND for "no change"; the difference is the uplift.

The model never replaces the evidence: the coach still sees the retrieved past matches. The model only
supplies a sharper probability (hybrid).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

# momentum: who is on top right now, who scored last, lead lost
MOMENTUM = ["m5_xg_for", "m5_xg_against", "m5_field_tilt", "last_goal", "mins_since_goal", "lost_lead"]
# cards and opponent: players on a yellow, opponent's back line, knockout match
CONTEXT2 = ["yellows_for", "yellows_against", "opp_back", "is_knockout"]
SHAPE = ["width", "depth", "centroid_x", "compactness", "line_height"]
STATE = (["minute", "goal_diff", "pre_xg_for", "pre_xg_against", "pre_shots_for", "pre_shots_against",
          "pre_possession", "pre_field_tilt", "pre_ppda_log", "man_diff", "elo_diff", "is_home", "subs_used"]
         + MOMENTUM + CONTEXT2 + [f"all_{f}" for f in SHAPE])
ACTIONS = ["no_change", "shape_change_attacking", "shape_change_defensive", "shape_change_neutral",
           "subs_only_attacking", "subs_only_defensive", "subs_only_neutral"]
# action description, incl. WHO is substituted: minutes played by the players taken off (fatigue),
# position change of the swap, forwards / defenders brought on
ACTION_FEATS = ["action_code", "formation_changed", "attacking_shift", "n_subs",
                "off_minutes", "sub_rank_change", "fw_on", "def_on"]
FEATURES = STATE + ACTION_FEATS
# LIVE model: only what the coach can give in the app (minute, score, the quick questions, red cards, venue).
# A model trained on features the app never has (Elo, team shape...) gets NaN at prediction time and
# extrapolates badly (train/serve mismatch), so the app uses this model.
LIVE_STATE = ["minute", "goal_diff", "pre_possession", "pre_xg_for", "pre_shots_for", "pre_xg_against",
              "pre_shots_against", "pre_field_tilt", "pre_ppda_log", "m5_field_tilt", "man_diff", "is_home",
              "yellows_for", "last_goal", "lost_lead", "opp_back", "is_knockout"]
MODEL_FILE = Path(__file__).resolve().parents[1] / "data" / "models" / "uplift.joblib"
LIVE_MODEL_FILE = Path(__file__).resolve().parents[1] / "data" / "models" / "uplift_live.joblib"


def _model(state_cols):
    # NaN-tolerant; action_code is categorical
    feats = state_cols + ACTION_FEATS
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
                                          min_samples_leaf=60, l2_regularization=1.0,
                                          categorical_features=[feats.index("action_code")],
                                          early_stopping=True, validation_fraction=0.1, random_state=0)


def design(df: pd.DataFrame, state_cols=None) -> pd.DataFrame:
    state_cols = state_cols or STATE
    X = pd.DataFrame(index=df.index)
    for c in state_cols:
        X[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    X["action_code"] = df["action_type"].map({a: i for i, a in enumerate(ACTIONS)}).fillna(0).astype(int)
    for c in ACTION_FEATS[1:]:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float) if c in df else np.nan
    return X[state_cols + ACTION_FEATS]


def coach_view(df: pd.DataFrame, mcq, mask_prob: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Replace the exact statistics by what a coach would click in the app (3 levels per question),
    optionally hiding answers at random ('don't know') so the model learns to work with gaps."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    rows = []
    for _, r in df.iterrows():
        ans = mcq.simulate(r.to_dict())
        if mask_prob:
            ans = {k: ("skip" if rng.random() < mask_prob else v) for k, v in ans.items()}
        rows.append(mcq.answers_to_state(ans))
    st = pd.DataFrame(rows, index=df.index)
    for c in LIVE_STATE[2:]:
        out[c] = st[c] if c in st else np.nan
    return out


class UpliftModel:
    def __init__(self, clf=None, action_defaults: dict | None = None, state_cols=None):
        self.clf, self.action_defaults = clf, action_defaults or {}
        self.state_cols = state_cols or STATE

    @staticmethod
    def defaults(df: pd.DataFrame) -> dict:
        """Typical action features of each action type (used to ask 'what if we did X?')."""
        g = df.groupby("action_type")
        med = {c: g[c].median() for c in ACTION_FEATS[2:] if c in df}
        return {a: {"formation_changed": float(a.startswith("shape_change")),
                    **{c: float(m.get(a, 0.0)) for c, m in med.items()}} for a in ACTIONS}

    @classmethod
    def fit(cls, df: pd.DataFrame, state_cols=None) -> "UpliftModel":
        state_cols = state_cols or STATE
        clf = _model(state_cols).fit(design(df, state_cols), df["improved"].astype(int))
        return cls(clf, cls.defaults(df), state_cols)

    def what_if(self, state: dict, actions: list[str] | None = None) -> pd.DataFrame:
        """P(improve) for every action (and no change) in one situation, plus uplift vs. no change."""
        actions = actions or ACTIONS
        rows = []
        for a in actions:
            r = {c: (np.nan if state.get(c) is None else state.get(c)) for c in self.state_cols}
            r.update(action_type=a, **self.action_defaults.get(a, {}))
            rows.append(r)
        X = design(pd.DataFrame(rows), self.state_cols)
        p = self.clf.predict_proba(X)[:, 1]
        out = pd.DataFrame({"action_type": actions, "model_p": p})
        p0 = out.loc[out.action_type == "no_change", "model_p"]
        out["model_uplift"] = out["model_p"] - (float(p0.iloc[0]) if len(p0) else np.nan)
        return out

    def save(self, path: Path = MODEL_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": self.clf, "defaults": self.action_defaults, "state_cols": self.state_cols}, path)

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> "UpliftModel | None":
        if not path.exists():
            return None
        d = joblib.load(path)
        return cls(d["clf"], d["defaults"], d.get("state_cols"))


def out_of_fold(df: pd.DataFrame, n_splits: int = 5, state_cols=None, train_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Leave-match-out predictions: every case is predicted by a model that never saw its match.
    train_df: optional different version of the same rows to TRAIN on (e.g. with random 'don't know' gaps),
    while df is what is predicted. Returns per case: p for the action taken, p if no change, best action."""
    state_cols = state_cols or STATE
    train_df = df if train_df is None else train_df
    out = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(df, groups=df["match_id"])):
        m = UpliftModel.fit(train_df.iloc[tr], state_cols)
        test = df.iloc[te]
        X = design(test, state_cols)
        p_taken = m.clf.predict_proba(X)[:, 1]
        # counterfactual predictions for every action
        preds = {}
        for a in ACTIONS:
            Xa = X.copy()
            Xa["action_code"] = ACTIONS.index(a)
            for k, v in m.action_defaults[a].items():
                Xa[k] = v
            preds[a] = m.clf.predict_proba(Xa)[:, 1]
        P = pd.DataFrame(preds, index=test.index)
        best = P.drop(columns="no_change").idxmax(axis=1)
        out.append(pd.DataFrame({"case_id": test["case_id"].values, "p_model": p_taken,
                                 "p_model_no_change": P["no_change"].values,
                                 "model_best": best.values,
                                 "model_best_uplift": (P.drop(columns="no_change").max(axis=1) - P["no_change"]).values,
                                 "fold": fold}))
        print(f"  fold {fold + 1}/{n_splits} done", flush=True)
    return pd.concat(out, ignore_index=True)
