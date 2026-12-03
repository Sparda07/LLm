"""Vector index over the case base (ChromaDB) + similarity search.

Two feature sets, because the two query sources know different things:
  * "full": event context + shape split by possession  -> for queries built from event data / 360
  * "cv"  : minute + score + overall shape (all_*)     -> for queries from broadcast video (CV cannot
                                                          tell who has the ball, so no ip_/op_ split)

Features are z-scored with statistics fitted on the case base, so every feature counts equally
in the L2 distance. Missing values are filled with the case-base median.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SHAPE = ["width", "depth", "centroid_x", "compactness", "line_height"]
CONTEXT = ["minute", "goal_diff"]
EVENT = ["pre_xg_for", "pre_xg_against", "pre_shots_for", "pre_shots_against",
         "pre_possession", "pre_field_tilt", "pre_ppda_log"]
# match context beyond minute/score: numbers on the pitch (red cards), team strength (pre-match Elo,
# earlier results only), home advantage, substitutions already used
EXTRA = ["man_diff", "elo_diff", "is_home", "subs_used"]
FEATURE_SETS = {
    "full": CONTEXT + EVENT + EXTRA + [f"ip_{f}" for f in SHAPE] + [f"op_{f}" for f in SHAPE],
    "cv": CONTEXT + [f"all_{f}" for f in SHAPE],
    # only what a coach says in chat (minute + score): searches ALL matches, no imputed values
    "context": CONTEXT,
}
META_COLS = ["case_id", "match_id", "match", "competition", "team", "opponent", "minute", "game_state",
             "goal_diff", "gd_band", "is_control", "has_360", "action_class", "action_type", "formation_before", "formation_after",
             "opp_formation", "subs_on", "subs_off", "improved", "delta_xgd", "post_goals_for",
             "post_goals_against", "struggling"]


def gd_band(goal_diff: int) -> int:
    """Goal-difference band used as a HARD filter: -3 means 'behind by 3 or more', +3 'ahead by 3 or more'.
    A team 1-7 down is only compared with teams at least 3 goals down, never with teams 1 goal down."""
    return int(max(-3, min(3, goal_diff)))


KNOCKOUT_STAGES = {"Round of 16", "Quarter-finals", "Semi-finals", "Final", "3rd Place Final",
                   "Play-offs - Semi-Finals", "Championship - Final", "1st Round"}


def load_cases(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["pre_ppda_log"] = np.log1p(df["pre_ppda"].clip(upper=50))  # PPDA is heavy-tailed
    df["gd_band"] = df["goal_diff"].map(gd_band)
    # opponent's back line from its formation code (StatsBomb writes back-5 systems as 3-x-x) -> 3 or 4
    first = pd.to_numeric(df["opp_formation"].astype(str).str[0], errors="coerce")
    df["opp_back"] = first.where(first.isin([3, 4, 5])).replace(5, 3)
    # knockout match: a draw is not enough / leads to extra time, so teams take different risks
    df["is_knockout"] = df["stage"].isin(KNOCKOUT_STAGES).astype(int)
    for c in ("subs_on", "subs_off"):
        df[c] = df[c].fillna("")
    return df


def describe(r) -> str:
    """Short text of one case — this is what the LLM reads as evidence."""
    if r["is_control"]:
        change = "made no change"
    else:
        parts = []
        if r["formation_before"] != r["formation_after"]:
            parts.append(f"switched {r['formation_before']} -> {r['formation_after']}")
        if r["subs_on"]:
            parts.append(f"brought on {r['subs_on']} for {r['subs_off']}")
        change = " and ".join(parts) or "made a like-for-like change"
    return (f"{r['match']} ({r['competition']}), minute {r['minute']}: {r['team']} was {r['game_state']} "
            f"{r['goals_for']}-{r['goals_against']} in {r['formation_before']} vs {r['opp_formation']}, "
            f"and {change}. Next 15 min: goals {r['post_goals_for']}-{r['post_goals_against']}, "
            f"xG difference changed by {r['delta_xgd']:+.2f} -> {'IMPROVED' if r['improved'] else 'did not improve'}.")


class CaseIndex:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._client = None          # ChromaDB is opened only when needed (build / vector search without
                                     # attached cases); the app searches in memory and never needs it
        scaler_file = self.db_path / "scalers.json"
        self.scalers = json.loads(scaler_file.read_text()) if scaler_file.exists() else {}

    @property
    def client(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.db_path))
        return self._client

    # ------------------------------------------------------------ build
    def build(self, df: pd.DataFrame) -> None:
        if "has_360" not in df:
            df = df.assign(has_360=True)
        full_df = df
        for name, cols in FEATURE_SETS.items():
            # the 'cv' set compares team SHAPE, which only exists for matches with 360 data
            df = full_df[full_df["has_360"]] if name == "cv" else full_df
            X = df[cols].astype(float)
            med, mu, sd = X.median(), X.mean(), X.std().replace(0, 1)
            self.scalers[name] = {"cols": cols, "median": med.to_dict(), "mean": mu.to_dict(), "std": sd.to_dict()}
            Z = ((X.fillna(med) - mu) / sd).values.tolist()
            try:
                self.client.delete_collection(f"cases_{name}")
            except Exception:
                pass
            col = self.client.create_collection(f"cases_{name}")  # default space = L2
            metas = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
                     for r in df[META_COLS].to_dict("records")]
            ids, docs = df["case_id"].tolist(), [describe(r) for _, r in df.iterrows()]
            step = 5000                      # ChromaDB refuses batches above ~5,400 records
            for i in range(0, len(ids), step):
                col.add(ids=ids[i:i + step], embeddings=Z[i:i + step], metadatas=metas[i:i + step],
                        documents=docs[i:i + step])
        (self.db_path / "scalers.json").write_text(json.dumps(self.scalers, indent=1))

    # ------------------------------------------------------------ query
    def vectorize(self, state: dict, feature_set: str) -> list[float]:
        s = self.scalers["full" if feature_set == "mcq" else feature_set]
        out = []
        for c in s["cols"]:
            v = state.get(c)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                v = s["median"][c]
            out.append((float(v) - s["mean"][c]) / s["std"][c])
        return out

    def attach_cases(self, df: pd.DataFrame) -> None:
        """Keep the case table in memory: the 2-feature 'context' search is then done with pandas
        (same ranking as the vector search, but milliseconds instead of ~10 s on 22k cases).
        With only minute + score many cases tie on distance; ties are broken by a fixed hash of the case id,
        i.e. a reproducible random order, so no season or league is favoured."""
        self.cases = df.assign(_tie=pd.util.hash_pandas_object(df["case_id"], index=False).values).reset_index(drop=True)
        # pre-computed z-scored matrices per feature set (exact brute-force kNN; ChromaDB's HNSW is approximate
        # and its metadata-filtered queries take ~10 s each on 22k cases)
        self._Z = {}
        for name, s in self.scalers.items():
            X = self.cases[s["cols"]].astype(float).fillna(pd.Series(s["median"]))
            self._Z[name] = ((X - pd.Series(s["mean"])) / pd.Series(s["std"])).values

    def _search_pandas(self, state, feature_set, k, controls, same_game_state, minute_window,
                       exclude_match, action_type) -> pd.DataFrame:
        d = self.cases
        m = d["is_control"] == controls
        if feature_set == "cv":
            m &= d["has_360"]              # team shape exists only for matches with 360 data
        if same_game_state and state.get("goal_diff") is not None:
            m &= d["gd_band"] == gd_band(int(state["goal_diff"]))
        if minute_window is not None and state.get("minute") is not None:
            m &= d["minute"].between(int(state["minute"]) - minute_window, int(state["minute"]) + minute_window)
        if exclude_match is not None:
            m &= d["match_id"] != int(exclude_match)
        if action_type:
            m &= d["action_type"] == action_type
        mask = m.values
        if not mask.any():
            return pd.DataFrame()
        sub = d[mask]
        if feature_set == "mcq":
            # minute + score + ONLY the statistics the coach answered (skipped ones are left out, not imputed)
            cols = FEATURE_SETS["full"]
            use = [i for i, c in enumerate(cols)
                   if c in CONTEXT or (c in EVENT + EXTRA and state.get(c) is not None)]
            q = np.array(self.vectorize(state, "full"))[use]
            dist = np.sqrt(((self._Z["full"][mask][:, use] - q) ** 2).sum(axis=1))
        else:
            q = np.array(self.vectorize(state, feature_set))
            dist = np.sqrt(((self._Z[feature_set][mask] - q) ** 2).sum(axis=1))
        top = sub.assign(distance=dist).sort_values(["distance", "_tie"]).head(k)
        out = top[META_COLS + ["distance"]].reset_index(drop=True)
        out["evidence"] = [describe(r) for _, r in top.iterrows()]
        return out

    def search(self, state: dict, feature_set: str = "full", k: int = 30, controls: bool = False,
               same_game_state: bool = True, minute_window: int | None = 15,
               exclude_match: int | None = None, action_type: str | None = None) -> pd.DataFrame:
        """k most similar cases. Hard filters (metadata) first, then L2 similarity."""
        if feature_set == "mcq" and getattr(self, "cases", None) is None:
            raise ValueError("the 'mcq' search needs the case table: call attach_cases() or pass cases= to recommend()")
        if getattr(self, "cases", None) is not None:
            return self._search_pandas(state, feature_set, k, controls, same_game_state, minute_window,
                                       exclude_match, action_type)
        conds = [{"is_control": controls}]
        if action_type:
            conds.append({"action_type": action_type})
        if same_game_state and state.get("goal_diff") is not None:
            conds.append({"gd_band": gd_band(int(state["goal_diff"]))})
        if minute_window is not None and state.get("minute") is not None:
            conds += [{"minute": {"$gte": int(state["minute"]) - minute_window}},
                      {"minute": {"$lte": int(state["minute"]) + minute_window}}]
        if exclude_match is not None:
            conds.append({"match_id": {"$ne": int(exclude_match)}})
        where = conds[0] if len(conds) == 1 else {"$and": conds}
        col = self.client.get_collection(f"cases_{feature_set}")
        res = col.query(query_embeddings=[self.vectorize(state, feature_set)], n_results=k, where=where,
                        include=["metadatas", "distances", "documents"])
        if not res["ids"][0]:
            return pd.DataFrame()
        out = pd.DataFrame(res["metadatas"][0])
        out["distance"] = np.sqrt(res["distances"][0])  # Chroma returns squared L2
        out["evidence"] = res["documents"][0]
        return out
