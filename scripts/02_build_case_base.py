"""Build the historical case base from StatsBomb events + lineups + 360 frames.

Two kinds of rows:
  * INTERVENTION case : STATE (15 min before) -> INTERVENTION (formation change / subs) -> OUTCOME (15 min after)
  * CONTROL case      : same STATE/OUTCOME, but the team made NO change in that period.
                        Needed because struggling teams often improve anyway (regression to the mean);
                        an intervention only "works" if it beats comparable controls.

Interventions by the same team within MERGE_GAP seconds are merged into one case
(coaches often make a sub and a formation change together).

Usage:  python scripts/02_build_case_base.py
Output: data/processed/cases.csv
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import SHAPE_FEATURES, aggregate_shapes, shape_from_positions  # noqa: E402

RAW = ROOT / "data" / "raw" / "statsbomb"
OUT = ROOT / "data" / "processed"

WINDOW = 15 * 60        # seconds before/after the decision point
MERGE_GAP = 3 * 60      # merge interventions of the same team within 3 minutes
MIN_AFTER = 8 * 60      # need at least 8 minutes of play after the decision point
CONTROL_MINUTES = range(50, 81, 5)   # candidate control points in the 2nd half
CONTROL_CLEAR = 3 * 60  # no intervention by that team from 3 min before to 15 min after

def load_competitions() -> dict:
    """All men's competitions downloaded by 01_download_statsbomb.py: {(comp, season): label}."""
    comps = json.loads((RAW / "competitions.json").read_text(encoding="utf-8"))
    return {(c["competition_id"], c["season_id"]): f"{c['competition_name']} {c['season_name']}"
            for c in comps if c["competition_gender"] == "male"}

SHIFT_THRESHOLD = 1.0   # lineup attack score change needed to call a change attacking/defensive
IMPROVE_XGD = 0.10      # without a goal, xG difference must rise by at least this to count as "improved"


# ---------------------------------------------------------------- small helpers
def position_rank(name: str | None) -> float:
    """How attacking a position is (0 = goalkeeper ... 5 = striker). Used to describe subs."""
    if not name:
        return np.nan
    n = name.lower()
    if "goalkeeper" in n:
        return 0
    if "wing back" in n:
        return 1.5
    if "back" in n:
        return 1
    if "defensive midfield" in n:
        return 2
    if "attacking midfield" in n:
        return 3.5
    if n in ("right midfield", "left midfield"):
        return 3
    if "midfield" in n:
        return 2.5
    if "wing" in n:
        return 4
    if "forward" in n or "striker" in n:
        return 5
    return np.nan


def t_sec(ev) -> int:
    return ev["minute"] * 60 + ev["second"]


def fmt_formation(f) -> str:
    return "-".join(str(f)) if f else "unknown"


def lineup_attack_score(lineup: dict) -> float:
    """How attacking the 10 outfield players are: mean position rank x 10.
    lineup = {player_id: position name}. Uses real positions, so 4-3-3 -> 4-2-3-1 is measured
    by where the players actually play, not by the digits of the formation code."""
    r = [position_rank(p) for p in lineup.values()]
    r = [x for x in r if not np.isnan(x) and x > 0]   # drop goalkeeper / unknown
    return float(np.mean(r)) * 10 if r else np.nan


def action_class(shift: float) -> str:
    """Direction of the intervention from the change in lineup attack score."""
    if shift >= SHIFT_THRESHOLD:
        return "more_attacking"
    if shift <= -SHIFT_THRESHOLD:
        return "more_defensive"
    return "neutral"


def lineup_from_tactics(tactics) -> dict:
    return {p["player"]["id"]: p["position"]["name"] for p in tactics["lineup"]}


# ---------------------------------------------------------------- window stats
def window_stats(events, team, t0, t1) -> dict:
    """Event-based stats for `team` (and its opponent) in [t0, t1)."""
    s = dict(xg_for=0.0, xg_against=0.0, shots_for=0, shots_against=0,
             passes_for=0, passes_against=0, ft_for=0, ft_against=0,
             def_actions_high=0, opp_passes_build=0, goals_for=0, goals_against=0)
    for ev in events:
        t = t_sec(ev)
        if not (t0 <= t < t1) or ev["period"] > 4:
            continue
        own = ev["team"]["name"] == team
        typ = ev["type"]["name"]
        loc = ev.get("location")
        if typ == "Shot":
            xg = ev["shot"].get("statsbomb_xg", 0.0)
            goal = ev["shot"]["outcome"]["name"] == "Goal"
            if own:
                s["xg_for"] += xg; s["shots_for"] += 1; s["goals_for"] += goal
            else:
                s["xg_against"] += xg; s["shots_against"] += 1; s["goals_against"] += goal
        elif typ == "Own Goal For":
            s["goals_for" if own else "goals_against"] += 1
        elif typ == "Pass":
            s["passes_for" if own else "passes_against"] += 1
            if loc and loc[0] >= 80:
                s["ft_for" if own else "ft_against"] += 1
            if not own and loc and loc[0] < 72:  # opponent building up in its own 60%
                s["opp_passes_build"] += 1
        elif own and typ in ("Interception", "Foul Committed", "Duel", "Block") and loc and loc[0] >= 48:
            s["def_actions_high"] += 1

    tot_p = s["passes_for"] + s["passes_against"]
    tot_ft = s["ft_for"] + s["ft_against"]
    return {
        "xg_for": s["xg_for"], "xg_against": s["xg_against"],
        "shots_for": s["shots_for"], "shots_against": s["shots_against"],
        "goals_for": s["goals_for"], "goals_against": s["goals_against"],
        "possession": s["passes_for"] / tot_p if tot_p else np.nan,       # pass-share proxy
        "field_tilt": s["ft_for"] / tot_ft if tot_ft else np.nan,         # share of final-third passes
        "ppda": s["opp_passes_build"] / max(s["def_actions_high"], 1),   # lower = more pressing
    }


RED = ("Red Card", "Second Yellow")


def discipline_before(events, team, idx) -> tuple[int, int, int]:
    """(red cards for team, red cards for opponent, substitutions already used by team) before position idx."""
    rf = ra = subs = 0
    for ev in events[:idx]:
        if ev["period"] > 4:
            continue
        own = ev["team"]["name"] == team
        card = (ev.get("foul_committed", {}).get("card", {}).get("name")
                or ev.get("bad_behaviour", {}).get("card", {}).get("name"))
        if card in RED:
            if own: rf += 1
            else: ra += 1
        if own and ev["type"]["name"] == "Substitution":
            subs += 1
    return rf, ra, subs


def history_before(events, team, idx, t_state) -> dict:
    """Momentum + bookings before position idx: who scored last and when, whether a lead was lost,
    and how many players of each team are currently on a yellow card (a booked defender cannot press)."""
    gd = max_lead = last = 0
    t_last = None
    booked = {True: set(), False: set()}
    for ev in events[:idx]:
        if ev["period"] > 4:
            continue
        own = ev["team"]["name"] == team
        typ = ev["type"]["name"]
        if (typ == "Shot" and ev["shot"]["outcome"]["name"] == "Goal") or typ == "Own Goal For":
            gd += 1 if own else -1
            last, t_last = (1 if own else -1), t_sec(ev)
            max_lead = max(max_lead, gd)
        pid = ev.get("player", {}).get("id")
        card = (ev.get("foul_committed", {}).get("card", {}).get("name")
                or ev.get("bad_behaviour", {}).get("card", {}).get("name"))
        if pid and card == "Yellow Card":
            booked[own].add(pid)
        elif pid and (card in RED or typ == "Substitution"):   # sent off or substituted: no longer at risk
            booked[own].discard(pid)
    return {"yellows_for": len(booked[True]), "yellows_against": len(booked[False]),
            "last_goal": last,                                  # +1 we scored last, -1 they did, 0 no goals yet
            "mins_since_goal": round((t_state - (t_last if t_last is not None else 0)) / 60, 1),
            "lost_lead": int(max_lead > 0 and gd <= 0)}


MOMENTUM = 5 * 60     # short window: who is on top RIGHT NOW (vs the 15-minute state window)


def score_before(events, team, idx) -> tuple[int, int]:
    """Score (for, against) from the events before position idx."""
    gf = ga = 0
    for ev in events[:idx]:
        if ev["period"] > 4:
            continue
        typ = ev["type"]["name"]
        if (typ == "Shot" and ev["shot"]["outcome"]["name"] == "Goal") or typ == "Own Goal For":
            if ev["team"]["name"] == team: gf += 1
            else: ga += 1
    return gf, ga


# ---------------------------------------------------------------- 360 shapes
def shape_window(events, frames_by_id, team, t0, t1) -> dict:
    """Median team shape of `team` from 360 frames: in possession (ip_), out of possession (op_)
    and all frames (all_). CV cannot tell possession, so CV queries use the all_ features."""
    in_pos, out_pos = [], []
    for ev in events:
        if not (t0 <= t_sec(ev) < t1):
            continue
        fr = frames_by_id.get(ev["id"])
        if not fr:
            continue
        acting = ev["team"]["name"] == team
        pts = []
        for p in fr["freeze_frame"]:
            if p.get("keeper"):
                continue
            if (p["teammate"] if acting else not p["teammate"]):
                x, y = p["location"]
                if not acting:  # frame is in the opponent's attacking direction -> flip
                    x, y = 120 - x, 80 - y
                pts.append((x, y))
        shp = shape_from_positions(np.array(pts)) if pts else None
        (in_pos if ev.get("possession_team", {}).get("name") == team else out_pos).append(shp)
    out = {}
    for prefix, frames in (("ip", in_pos), ("op", out_pos), ("all", in_pos + out_pos)):
        out.update({f"{prefix}_{k}": v for k, v in aggregate_shapes(frames).items()})
    return out


# ---------------------------------------------------------------- one row
def make_row(ctx, team, t_state, t_after0, idx, extra) -> dict | None:
    """State in [t_state-15min, t_state), outcome in [t_after0, t_after0+15min)."""
    events, frames_by_id, match_end = ctx["events"], ctx["frames_by_id"], ctx["match_end"]
    after_duration = min(WINDOW, match_end - t_after0)
    if after_duration < MIN_AFTER:
        return None
    gf, ga = score_before(events, team, idx)
    reds_for, reds_against, subs_used = discipline_before(events, team, idx)
    pre = window_stats(events, team, t_state - WINDOW, t_state)
    m5 = window_stats(events, team, t_state - MOMENTUM, t_state)
    post = window_stats(events, team, t_after0, t_after0 + WINDOW)
    norm_m5 = MOMENTUM / max(min(MOMENTUM, t_state), 1)
    norm_pre = WINDOW / max(min(WINDOW, t_state), 1)   # scale counts to a full 15-min window
    norm_post = WINDOW / max(after_duration, 1)
    xgd_pre = (pre["xg_for"] - pre["xg_against"]) * norm_pre
    xgd_post = (post["xg_for"] - post["xg_against"]) * norm_post
    row = {
        "match_id": ctx["mid"], "competition": ctx["label"], "match": ctx["match_name"],
        "has_360": ctx["has_360"],   # False -> no player positions, team-shape features are empty
        "match_date": ctx["date"], "stage": ctx["stage"],
        "team": team, "opponent": ctx["opp"][team],
        "minute": t_state // 60,
        "goals_for": gf, "goals_against": ga, "goal_diff": gf - ga,
        "team_id": ctx["team_ids"].get(team), "is_home": int(ctx["team_ids"].get(team) == ctx["home_id"]),
        "reds_for": reds_for, "reds_against": reds_against,
        "man_diff": reds_against - reds_for,      # +1 = we have one player more on the pitch
        "subs_used": subs_used,
        "game_state": "losing" if gf < ga else ("drawing" if gf == ga else "winning"),
        "pre_xg_for": pre["xg_for"] * norm_pre, "pre_xg_against": pre["xg_against"] * norm_pre,
        "pre_shots_for": pre["shots_for"] * norm_pre, "pre_shots_against": pre["shots_against"] * norm_pre,
        "pre_possession": pre["possession"], "pre_field_tilt": pre["field_tilt"], "pre_ppda": pre["ppda"],
        "m5_xg_for": m5["xg_for"] * norm_m5, "m5_xg_against": m5["xg_against"] * norm_m5,
        "m5_field_tilt": m5["field_tilt"],
        **history_before(events, team, idx, t_state),
        **shape_window(events, frames_by_id, team, t_state - WINDOW, t_state),
        "post_minutes": round(after_duration / 60, 1),
        "post_xg_for": post["xg_for"] * norm_post, "post_xg_against": post["xg_against"] * norm_post,
        "post_goals_for": post["goals_for"], "post_goals_against": post["goals_against"],
        "delta_xgd": xgd_post - xgd_pre,
        # final result (regular + extra time, no shoot-out) -> used for the "how realistic is a comeback" check
        "final_goals_for": ctx["final"][team][0], "final_goals_against": ctx["final"][team][1],
    }
    row.update(extra)
    return row


# ---------------------------------------------------------------- one match
def build_match(mid, meta, label) -> list[dict]:
    events = json.loads((RAW / "events" / f"{mid}.json").read_text(encoding="utf-8"))
    lineups = json.loads((RAW / "lineups" / f"{mid}.json").read_text(encoding="utf-8"))
    p360 = RAW / "three-sixty" / f"{mid}.json"
    frames = json.loads(p360.read_text(encoding="utf-8")) if p360.exists() else []

    # team names from the events themselves (match lists sometimes spell clubs differently)
    teams = [ev["team"]["name"] for ev in events if ev["type"]["name"] == "Starting XI"][:2]
    ctx = {
        "events": events, "frames_by_id": {f["event_uuid"]: f for f in frames},
        "match_end": max(t_sec(e) for e in events if e["period"] <= 4),
        "mid": mid, "label": label, "match_name": f"{teams[0]} vs {teams[1]}",
        "date": meta.get("match_date"), "stage": meta.get("competition_stage", {}).get("name"),
        "opp": {teams[0]: teams[1], teams[1]: teams[0]},
        "final": {tm: score_before(events, tm, len(events)) for tm in teams},
        "team_ids": {ev["team"]["name"]: ev["team"]["id"] for ev in events if ev["type"]["name"] == "Starting XI"},
        "home_id": meta.get("home_team", {}).get("home_team_id"),
        "has_360": bool(frames),
    }

    # position a substitute played when he came on
    on_position = {}
    for tm in lineups:
        for pl in tm["lineup"]:
            for pos in pl.get("positions", []):
                if "Substitution - On" in (pos.get("start_reason") or ""):
                    on_position[pl["player_id"]] = pos["position"]

    # formation timeline per team: list of (time, formation)
    # + the on-pitch lineup {player_id: position} just before / after every intervention event
    timeline = {tm: [] for tm in teams}
    lineup = {tm: {} for tm in teams}
    lu_before, lu_after = {}, {}
    on_time = {}       # second each player entered the pitch (starters 0) -> minutes played when taken off
    raw_iv = []
    for i, ev in enumerate(events):
        typ, tm = ev["type"]["name"], ev["team"]["name"]
        if typ == "Starting XI":
            timeline[tm].append((0, ev["tactics"]["formation"]))
            lineup[tm] = lineup_from_tactics(ev["tactics"])
            on_time.update({pid: 0 for pid in lineup[tm]})
        if typ == "Substitution":
            on_time.setdefault(ev["substitution"]["replacement"]["id"], t_sec(ev))
        if ev["period"] > 4 or typ not in ("Tactical Shift", "Substitution"):
            continue
        lu_before[i] = dict(lineup[tm])
        if typ == "Tactical Shift":
            timeline[tm].append((t_sec(ev), ev["tactics"]["formation"]))
            lineup[tm] = lineup_from_tactics(ev["tactics"])
        else:
            off_pos = lineup[tm].pop(ev["player"]["id"], ev.get("position", {}).get("name"))
            rep = ev["substitution"]["replacement"]["id"]
            lineup[tm][rep] = on_position.get(rep, off_pos)
        lu_after[i] = dict(lineup[tm])
        raw_iv.append((i, ev))

    def formation_at(tm, t):
        f = None
        for tt, ff in timeline[tm]:
            if tt < t: f = ff
        return f

    # merge interventions of the same team that are close in time
    # (tracked per team, so an opponent's change in between does not split a group)
    groups, open_group = [], {}
    for i, ev in raw_iv:
        tm = ev["team"]["name"]
        g = open_group.get(tm)
        if g and g["period"] == ev["period"] and t_sec(ev) - g["t_last"] <= MERGE_GAP:
            g["events"].append((i, ev)); g["t_last"] = t_sec(ev)
        else:
            g = {"team": tm, "period": ev["period"], "events": [(i, ev)], "t_last": t_sec(ev)}
            groups.append(g); open_group[tm] = g

    rows = []
    for g in groups:
        tm = g["team"]
        first_i, first_ev = g["events"][0]
        t = t_sec(first_ev)
        f_before, f_after = formation_at(tm, t), formation_at(tm, g["t_last"] + 1)
        subs_off, subs_on = [], []
        off_minutes, rank_off, rank_on = [], [], []
        for _, ev in g["events"]:
            if ev["type"]["name"] == "Substitution":
                rep = ev["substitution"]["replacement"]
                off_pos = ev.get("position", {}).get("name")
                subs_off.append(f"{ev['player']['name']} ({off_pos})")
                subs_on.append(f"{rep['name']} ({on_position.get(rep['id'])})")
                off_minutes.append((t_sec(ev) - on_time.get(ev["player"]["id"], 0)) / 60)
                rank_off.append(position_rank(off_pos))
                rank_on.append(position_rank(on_position.get(rep["id"]) or off_pos))
        ron = [r for r in rank_on if not np.isnan(r)]
        rank_change = np.nansum(rank_on) - np.nansum(rank_off) if subs_on else 0.0
        last_i = g["events"][-1][0]
        shift = lineup_attack_score(lu_after[last_i]) - lineup_attack_score(lu_before[first_i])
        shift = 0.0 if np.isnan(shift) else round(shift, 2)
        row = make_row(ctx, tm, t, g["t_last"], first_i, {
            # period is part of the id: 1st-half stoppage time and the 2nd-half kick-off both read 45:00
            "case_id": f"{mid}_{tm}_p{g['period']}_{t}", "is_control": False,
            "formation_before": fmt_formation(f_before), "formation_after": fmt_formation(f_after),
            "opp_formation": fmt_formation(formation_at(ctx["opp"][tm], t)),
            "formation_changed": f_before != f_after,
            "n_subs": len(subs_on), "subs_off": "; ".join(subs_off), "subs_on": "; ".join(subs_on),
            "attacking_shift": shift,
            # who is substituted: fatigue of the players taken off, and how the positions change
            "off_minutes": round(float(np.mean(off_minutes)), 1) if off_minutes else 0.0,
            "sub_rank_change": round(float(rank_change), 2),       # + = a more attacking player came on
            "fw_on": sum(r >= 4 for r in ron),                     # wingers / forwards brought on
            "def_on": sum(0 < r <= 1.5 for r in ron),              # full/centre/wing backs brought on
            "action_class": action_class(shift),
            # finer label used for recommendations: what kind of change x in which direction
            "action_type": ("shape_change_" if f_before != f_after else "subs_only_")
                           + action_class(shift).replace("more_", ""),
        })
        if row: rows.append(row)

    # control points: 2nd-half moments where the team changed nothing around that time
    iv_times = {tm: [t_sec(ev) for _, ev in raw_iv if ev["team"]["name"] == tm] for tm in teams}
    for tm in teams:
        for m in CONTROL_MINUTES:
            t = m * 60
            if any(t - CONTROL_CLEAR <= ti <= t + WINDOW for ti in iv_times[tm]):
                continue
            idx = next((i for i, ev in enumerate(events) if ev["period"] == 2 and t_sec(ev) >= t), None)
            if idx is None:
                continue
            f = formation_at(tm, t)
            row = make_row(ctx, tm, t, t, idx, {
                "case_id": f"{mid}_{tm}_{t}_ctrl", "is_control": True,
                "formation_before": fmt_formation(f), "formation_after": fmt_formation(f),
                "opp_formation": fmt_formation(formation_at(ctx["opp"][tm], t)),
                "formation_changed": False, "n_subs": 0, "subs_off": "", "subs_on": "",
                "attacking_shift": 0.0, "off_minutes": 0.0, "sub_rank_change": 0.0, "fw_on": 0, "def_on": 0,
                "action_class": "no_change", "action_type": "no_change",
            })
            if row: rows.append(row)
    return rows


def _build_safe(args):
    mid, meta, label = args
    try:
        return build_match(mid, meta, label)
    except Exception as e:          # one broken file must not stop 2,600 matches
        print(f"  skipped match {mid}: {e}", flush=True)
        return []


def pre_match_elo(metas: list[dict], k: float = 20.0, home_adv: float = 60.0) -> dict:
    """Pre-match Elo rating of both teams for every match: {(match_id, team_id): rating}.
    Matches are processed in date order and a rating only uses EARLIER results (no leakage).
    Goal-difference multiplier as in World Football Elo. Unknown teams start at 1500."""
    rating, out = {}, {}
    for m in sorted(metas, key=lambda m: (m.get("match_date") or "", m.get("kick_off") or "")):
        h, a = m["home_team"]["home_team_id"], m["away_team"]["away_team_id"]
        rh, ra = rating.get(h, 1500.0), rating.get(a, 1500.0)
        out[(m["match_id"], h)], out[(m["match_id"], a)] = rh, ra
        hs, as_ = m.get("home_score"), m.get("away_score")
        if hs is None or as_ is None:
            continue
        exp_h = 1 / (1 + 10 ** ((ra - rh - home_adv) / 400))
        res_h = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
        gd = abs(hs - as_)
        mult = 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)
        delta = k * mult * (res_h - exp_h)
        rating[h], rating[a] = rh + delta, ra - delta
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for (comp, season), label in load_competitions().items():
        mf = RAW / "matches" / str(comp) / f"{season}.json"
        if not mf.exists():
            continue
        for m in json.loads(mf.read_text(encoding="utf-8")):
            if (RAW / "events" / f"{m['match_id']}.json").exists():
                jobs.append((m["match_id"], m, label))
    print(f"building cases from {len(jobs)} matches on {os.cpu_count()} CPU cores ...", flush=True)
    rows = []
    with ProcessPoolExecutor() as ex:
        for i, r in enumerate(ex.map(_build_safe, jobs, chunksize=4), 1):
            rows += r
            if i % 250 == 0:
                print(f"  {i}/{len(jobs)} matches", flush=True)
    df = pd.DataFrame(rows)

    # team strength: pre-match Elo of the team and of the opponent (only earlier results are used)
    elo = pre_match_elo([meta for _, meta, _ in jobs])
    team_pairs = {mid: (meta["home_team"]["home_team_id"], meta["away_team"]["away_team_id"]) for mid, meta, _ in jobs}
    opp_id = [team_pairs[m][1] if t == team_pairs[m][0] else team_pairs[m][0] for m, t in zip(df["match_id"], df["team_id"])]
    df["elo_team"] = [elo.get((m, t), 1500.0) for m, t in zip(df["match_id"], df["team_id"])]
    df["elo_opp"] = [elo.get((m, o), 1500.0) for m, o in zip(df["match_id"], opp_id)]
    df["elo_diff"] = df["elo_team"] - df["elo_opp"]

    # outcome label: did the team's situation improve in the 15 minutes after?
    df["goal_diff_after"] = df["post_goals_for"] - df["post_goals_against"]
    # improved = outscored the opponent, or level on goals but xG difference rose by >= IMPROVE_XGD
    df["improved"] = (df["goal_diff_after"] > 0) | ((df["goal_diff_after"] == 0) & (df["delta_xgd"] >= IMPROVE_XGD))
    df["struggling"] = (df["game_state"] != "winning") & (df["minute"] >= 55) & (df["pre_xg_for"] <= df["pre_xg_against"])
    df.to_csv(OUT / "cases.csv", index=False)

    iv, ct = df[~df.is_control], df[df.is_control]
    print(f"intervention cases: {len(iv)} | control cases: {len(ct)} | matches: {df.match_id.nunique()} "
          f"({df[df.has_360].match_id.nunique()} with 360 data)")
    print(f"formation changes: {int(iv.formation_changed.sum())}")
    print("action classes:", iv.action_class.value_counts().to_dict())
    print("\nIMPROVED RATE  (intervention vs no-change control)")
    for name, mask_iv, mask_ct in [
        ("all", iv.index == iv.index, ct.index == ct.index),
        ("struggling", iv.struggling, ct.struggling),
        ("losing, 55+", (iv.game_state == "losing") & (iv.minute >= 55), (ct.game_state == "losing") & (ct.minute >= 55)),
    ]:
        print(f"  {name:12s} intervention {iv[mask_iv].improved.mean():.3f} (n={mask_iv.sum():4d})"
              f" | control {ct[mask_ct].improved.mean():.3f} (n={mask_ct.sum():4d})")
    s = iv[iv.struggling]
    print("\nstruggling, by action class:")
    print(s.groupby("action_class").improved.agg(["mean", "size"]).round(3).to_string())
    print("\nall interventions, by action type:")
    print(iv.groupby("action_type").improved.agg(["mean", "size"]).round(3).to_string())


if __name__ == "__main__":
    main()
