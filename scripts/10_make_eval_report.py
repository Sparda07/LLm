"""Build the evaluation workbook for the supervisor (Excel) + ROC / AUC / calibration figures.

Reads whatever results exist in data/eval and data/cv (re-run it after new evaluations):
  data/eval/backtest_full.csv, backtest_cv.csv, metrics.json      (07_evaluate.py)
  data/eval/rag_eval.json, rag_eval_answers.csv, rag_eval_safety.csv (08_evaluate_rag.py)
  data/cv/eval_v2/gsr_eval.csv, feature_error_table_local.csv      (Colab step 6 / 09_cv_feature_eval.py)

Usage:  python scripts/10_make_eval_report.py
Output: <thesis folder>/Evaluation/FootballMind_Evaluation.xlsx and the PNG figures next to it.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.drawing.image import Image as XLImage  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from sklearn.metrics import auc, brier_score_loss, roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL, CV = ROOT / "data" / "eval", ROOT / "data" / "cv"
OUT = ROOT.parent / "Evaluation"
OUT.mkdir(exist_ok=True)

GREEN, AMBER, GREY = "#1f7a4d", "#d08c1a", "#8a948f"
PREDICTORS = [("p_system", "FootballMind (action-specific, retrieved cases)", GREEN),
              ("p_no_change_similar", "Ablation: retrieved situations only (no action info)", AMBER),
              ("p_action_avg", "Baseline: average success of that change", GREY),
              ("p_global", "Baseline: global average", "#c4cbc7")]
FSETS = ("full", "cv", "context", "mcq")
LADDER = [("context", "Minute + score only\n(what the coach types)"),
          ("cv", "+ team shape from video"),
          ("mcq", "+ 5 one-click answers\n(MCQ, simulated)"),
          ("full", "+ exact match statistics\n(upper bound)")]


def uplift_figure(path: Path) -> dict:
    """Retrieval statistics vs the trained uplift model, for full statistics and for the coach's inputs."""
    full, live = load_json(EVAL / "uplift_metrics.json"), load_json(EVAL / "uplift_live_metrics.json")
    if not full or not live:
        return {}
    groups = [("Full match statistics", full["retrieval (current system)"], full["uplift model"]),
              ("Coach's quick answers (app)", live["retrieval with MCQ (current app)"], live["live uplift model (all questions answered)"])]
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=150)
    x = np.arange(len(groups))
    for i, (lab, colour) in enumerate((("Retrieval statistics", GREY), ("Uplift model (gradient boosting)", GREEN))):
        vals = [g[1 + i]["auc"] for g in groups]
        ax.bar(x + (i - .5) * .36, vals, .34, color=colour, label=lab)
        for xi, v, g in zip(x, vals, groups):
            ax.text(xi + (i - .5) * .36, v + .005, f"{v:.3f}\nacc {g[1 + i]['accuracy']:.1%}", ha="center", fontsize=7.5)
    ax.axhline(.5, ls="--", c="#1b2420", lw=1)
    ax.set_xticks(x, [g[0] for g in groups], fontsize=9); ax.set_ylim(.45, .78); ax.set_ylabel("AUC (leave-match-out)")
    ax.set_title("Effect of the uplift model", fontsize=10.5, fontweight="bold", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return {"full": full, "live": live}


def ladder_figure(bts: dict, path: Path) -> list:
    """How much each kind of information adds (AUC with 95% bootstrap CI)."""
    rows = []
    for fs, label in LADDER:
        if fs not in bts:
            continue
        d = bts[fs].dropna(subset=["p_system"])
        a = roc_auc_score(d.improved, d.p_system)
        lo, hi = bootstrap_auc(d.improved, d.p_system, n=500)
        acc = ((d.p_system >= .5).astype(int) == d.improved).mean()
        rows.append({"set": fs, "label": label, "auc": a, "lo": lo, "hi": hi, "acc": acc, "n": len(d)})
    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=150)
    x = np.arange(len(rows))
    colours = ["#c4cbc7", GREY, AMBER, GREEN][-len(rows):] if len(rows) == 4 else [GREY] * len(rows)
    for xi, r, c in zip(x, rows, colours):
        ax.bar(xi, r["auc"], .6, color=c)
        ax.errorbar(xi, r["auc"], yerr=[[r["auc"] - r["lo"]], [r["hi"] - r["auc"]]], fmt="none", ecolor="#1b2420", capsize=4, lw=1)
        ax.text(xi, r["hi"] + .006, f"AUC {r['auc']:.3f}\nacc {r['acc']:.1%}", ha="center", fontsize=7.5)
    ax.axhline(.5, ls="--", c="#1b2420", lw=1); ax.text(len(rows) - .55, .502, "chance", fontsize=7)
    ax.set_xticks(x, [r["label"] for r in rows], fontsize=7.5); ax.set_ylim(.45, .72)
    ax.set_ylabel("AUC (leave-one-match-out)")
    ax.set_title("What information the system needs: AUC by input", fontsize=10.5, fontweight="bold", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return rows
V351 = EVAL / "v351"          # results before the data expansion (351 matches, before LLM fixes)


def data_expansion_figure(path: Path) -> dict:
    """Same queries answered with the 351-match and the 2,651-match case base (full features)."""
    o, n = V351 / "backtest_full.csv", EVAL / "backtest_full.csv"
    if not (o.exists() and n.exists()):
        return {}
    o, n = pd.read_csv(o), pd.read_csv(n)
    common = set(o.case_id) & set(n.case_id)
    res = {}
    for tag, b in (("351 matches", o), ("2,651 matches", n)):
        b = b[b.case_id.isin(common)].dropna(subset=["p_system"])
        hi = b[b.p_system >= .7]
        res[tag] = {"AUC": roc_auc_score(b.improved, b.p_system),
                    "Accuracy": ((b.p_system >= .5).astype(int) == b.improved).mean(),
                    "Right when ≥70% sure": hi.improved.mean(), "n": len(b)}
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=150)
    metrics_ = ["AUC", "Accuracy", "Right when ≥70% sure"]
    x = np.arange(len(metrics_))
    for i, (tag, colour) in enumerate((("351 matches", GREY), ("2,651 matches", GREEN))):
        vals = [res[tag][m] for m in metrics_]
        ax.bar(x + (i - .5) * .36, vals, .34, color=colour, label=f"{tag}")
        for xi, v in zip(x, vals):
            ax.text(xi + (i - .5) * .36, v + .01, f"{v:.3f}" if v < 1 else "", ha="center", fontsize=8)
    ax.axhline(.5, ls="--", c="#1b2420", lw=1); ax.text(2.45, .505, "chance", fontsize=7)
    ax.set_xticks(x, metrics_, fontsize=9); ax.set_ylim(.4, .85)
    ax.set_title(f"Effect of expanding the case base (identical {res['351 matches']['n']} queries)",
                 fontsize=10, fontweight="bold", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return res


def rag_before_after_figure(path: Path) -> bool:
    o, n = V351 / "rag_eval.json", EVAL / "rag_eval.json"
    if not (o.exists() and n.exists()):
        return False
    o, n = json.loads(o.read_text()), json.loads(n.read_text())
    rows = [("Context Precision", "retrieval", "context_precision", 1), ("Context Recall@k", "retrieval", "context_recall_at_k", 1),
            ("Faithfulness (numbers)", "generation", "faithfulness_numbers", 1),
            ("Citation Accuracy", "generation", "citation_accuracy_supports_recommendation", 1),
            ("Instruction Following", "generation", "instruction_following", 1),
            ("Answer Relevance (/5)", "generation", "answer_relevance_1to5", 5),
            ("Helpfulness (/5)", "generation", "helpfulness_1to5", 5),
            ("Follow-up Relevance (/5)", "generation", "response_relevance_followups_1to5", 5),
            ("Consistency (repeat)", "generation", "consistency_repeat_same_formation", 1),
            ("Task Completion", "generation", "task_completion_rate", 1)]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, g, k, scale) in zip(y, rows):
        a, b = o.get(g, {}).get(k), n.get(g, {}).get(k)
        if a is None or b is None:
            continue
        a, b = a / scale, b / scale
        ax.plot([a, b], [yi, yi], color="#c4cbc7", lw=3, zorder=1)
        ax.scatter([a], [yi], color=GREY, s=50, zorder=2); ax.scatter([b], [yi], color=GREEN, s=60, zorder=3)
        ax.text(max(a, b) + .02, yi, f"{a * scale:.2f} → {b * scale:.2f}" if scale == 5 else f"{a:.0%} → {b:.0%}",
                va="center", fontsize=7.5)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8); ax.set_xlim(0, 1.25)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"], fontsize=7.5)
    ax.scatter([], [], color=GREY, label="Before (351 matches, first LLM setup)")
    ax.scatter([], [], color=GREEN, label="After (2,651 matches, LLM fixes)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    ax.set_title("RAG evaluation: before vs after improvements", fontsize=10, fontweight="bold", loc="left")
    ax.grid(axis="x", color="#e4e9e6", lw=.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return True


def load_json(p):
    return json.loads(p.read_text()) if p.exists() else {}


# ====================================================================== figures
def roc_figure(bt: pd.DataFrame, title: str, path: Path) -> dict:
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=150)
    aucs = {}
    for col, label, colour in PREDICTORS:
        d = bt.dropna(subset=[col])
        if d.improved.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(d.improved, d[col])
        aucs[col] = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colour, lw=2.4 if col == "p_system" else 1.4,
                label=f"{label}  (AUC = {aucs[col]:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="#b0b7b3", lw=1, label="Chance (AUC = 0.500)")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(color="#e4e9e6", lw=.7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return aucs


def auc_bar_figure(rows: list, path: Path):
    """AUC of every predictor for both feature sets, with bootstrap 95% CI."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    labels = [r["label"] for r in rows]
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.barh(yi, r["auc"], color=r["colour"], height=.6)
        ax.errorbar(r["auc"], yi, xerr=[[r["auc"] - r["lo"]], [r["hi"] - r["auc"]]], fmt="none", ecolor="#1b2420", capsize=3, lw=1)
        ax.text(r["hi"] + .01, yi, f"{r['auc']:.3f}", va="center", fontsize=8)
    ax.axvline(.5, ls="--", c="#1b2420", lw=1); ax.text(.5, len(rows) - .45, " chance", fontsize=7.5)
    ax.set_yticks(y, labels, fontsize=7.5); ax.set_xlim(.25, .8); ax.set_xlabel("AUC (higher is better, 0.5 = chance)")
    ax.set_title("AUC comparison (95% bootstrap CI)", fontsize=10.5, fontweight="bold", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def bootstrap_auc(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1:
            vals.append(roc_auc_score(y[i], p[i]))
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def calibration_figure(bt_full: pd.DataFrame, bt_cv: pd.DataFrame | None, path: Path):
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=150)
    ax.plot([0, 1], [0, 1], ls="--", c="#b0b7b3", label="Perfect calibration")
    bins = [0, .3, .4, .5, .6, .7, 1.01]
    for bt, label, colour in ((bt_full, "Full features", GREEN), (bt_cv, "CV features", AMBER)):
        if bt is None:
            continue
        d = bt.dropna(subset=["p_system"]).assign(b=lambda t: pd.cut(t.p_system, bins, right=False))
        g = d.groupby("b", observed=True).agg(p=("p_system", "mean"), y=("improved", "mean"), n=("improved", "size"))
        ax.plot(g.p, g.y, "o-", color=colour, label=label)
        for _, r in g.iterrows():
            ax.annotate(f"n={int(r.n)}", (r.p, r.y), textcoords="offset points",
                        xytext=(4, -10) if colour == GREEN else (4, 6), fontsize=6.5, color=colour)
    ax.set_xlabel("Predicted probability of improving"); ax.set_ylabel("Observed share that improved")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False); ax.grid(color="#e4e9e6", lw=.7)
    ax.set_title("Calibration (reliability diagram)", fontsize=10.5, fontweight="bold", loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def advice_figure(bt: pd.DataFrame, path: Path):
    groups = [("Did something else", bt[(bt.action_taken != bt.recommended) & bt.recommended.notna()]),
              ("Did what the system recommends", bt[bt.action_taken == bt.recommended]),
              ("...and confidence was HIGH", bt[(bt.action_taken == bt.recommended) & (bt.rec_level == "high")])]
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
    for i, (lab, g) in enumerate(groups):
        ax.barh(2 - i, g.improved.mean() * 100, color=[GREY, AMBER, GREEN][i], height=.6)
        ax.text(g.improved.mean() * 100 + 1, 2 - i, f"{g.improved.mean():.1%}  (n={len(g)})", va="center", fontsize=8)
    ax.set_yticks([2, 1, 0], [g[0] for g in groups], fontsize=8); ax.set_xlim(0, 100)
    ax.set_xlabel("Teams that improved in the next 15 minutes (%)")
    ax.set_title("Outcome when teams' real changes matched the advice (observational)", fontsize=10, fontweight="bold", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def overview_figure(items: list, path: Path):
    """One-page scorecard: every metric on a 0-100% scale, grouped and coloured by quality band.
    items = [(group, label, value_0to1, display_text, reference_0to1 or None)]"""
    items = [it for it in items if it[2] is not None and not (isinstance(it[2], float) and np.isnan(it[2]))]
    groups = list(dict.fromkeys(it[0] for it in items))
    n = len(items) + len(groups)
    fig, ax = plt.subplots(figsize=(8.6, 0.34 * n + 1.4), dpi=150)
    y, yticks, ylabels = n, [], []
    for g in groups:
        y -= 1
        ax.text(-0.01, y, g, ha="right", va="center", fontsize=9, fontweight="bold", color="#1f7a4d",
                transform=ax.get_yaxis_transform())
        for grp, label, v, txt, ref in items:
            if grp != g:
                continue
            y -= 1
            colour = GREEN if v >= .75 else (AMBER if v >= .5 else "#c0504d")
            ax.barh(y, v * 100, color=colour, height=.62)
            ax.text(min(v * 100, 100) + 1, y, txt, va="center", fontsize=7.5)
            if ref is not None:
                ax.plot([ref * 100] * 2, [y - .36, y + .36], color="#1b2420", lw=1.6)
            yticks.append(y); ylabels.append(label)
    ax.set_yticks(yticks, ylabels, fontsize=7.8)
    ax.set_xlim(0, 118); ax.set_ylim(y - .8, n - .2)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=7.5)
    ax.grid(axis="x", color="#e4e9e6", lw=.7); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("FootballMind evaluation overview", fontsize=12, fontweight="bold", loc="left", pad=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, AMBER, "#c0504d")] + \
              [plt.Line2D([0], [0], color="#1b2420", lw=1.6)]
    ax.legend(handles, ["≥ 75%", "50–75%", "< 50%", "baseline / chance"], fontsize=7, ncol=4,
              loc="upper center", bbox_to_anchor=(0.45, -0.035 * 30 / max(n, 30)), frameon=False)
    fig.text(0.01, 0.005, "1–5 ratings shown as (rating − 1) / 4. AUC shown on its own scale (0.5 = chance). "
             "LLM-judge scores are from a local 7B model; human ratings pending.", fontsize=6.5, color="#5b6b63")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


# ====================================================================== workbook helpers
HEAD = PatternFill("solid", fgColor="1F7A4D")
SUB = PatternFill("solid", fgColor="E3F1E9")
THIN = Border(bottom=Side(style="thin", color="D9E2DC"))


def write_table(ws, df: pd.DataFrame, start_row: int = 1, title: str | None = None, note: str | None = None) -> int:
    r = start_row
    if title:
        ws.cell(r, 1, title).font = Font(bold=True, size=13, color="1F7A4D"); r += 1
    if note:
        ws.cell(r, 1, note).font = Font(italic=True, size=9, color="5B6B63"); r += 1
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(r, j, str(c)); cell.font = Font(bold=True, color="FFFFFF"); cell.fill = HEAD
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(df.itertuples(index=False), r + 1):
        for j, v in enumerate(row, 1):
            if isinstance(v, (np.floating, float)) and np.isnan(v):
                v = None
            elif isinstance(v, np.generic):
                v = v.item()
            cell = ws.cell(i, j, v); cell.border = THIN
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(v, float):
                cell.number_format = "0.000"
    return r + len(df) + 2


def autosize(ws, widths: dict | None = None, default=16):
    for col in range(1, ws.max_column + 1):
        letter = get_column_letter(col)
        ws.column_dimensions[letter].width = (widths or {}).get(letter, default)


def add_image(ws, path: Path, anchor: str, width_px: int = 560):
    if path.exists():
        img = XLImage(str(path))
        ratio = width_px / img.width
        img.width, img.height = width_px, int(img.height * ratio)
        ws.add_image(img, anchor)


def pct(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 3)


# ====================================================================== main
def main():
    metrics = load_json(EVAL / "metrics.json")
    rag = load_json(EVAL / "rag_eval.json")
    bts = {fs: pd.read_csv(EVAL / f"backtest_{fs}.csv") for fs in FSETS if (EVAL / f"backtest_{fs}.csv").exists()}

    # ---- figures
    aucs, auc_rows = {}, []
    for fs, bt in bts.items():
        aucs[fs] = roc_figure(bt, f"ROC curve ({fs} features)\npredicting: improved in the next 15 minutes",
                              OUT / f"roc_{fs}.png")
        for col, label, colour in PREDICTORS[:3]:
            d = bt.dropna(subset=[col])
            lo, hi = bootstrap_auc(d.improved, d[col])
            auc_rows.append({"label": f"[{fs}] {label}", "auc": aucs[fs][col], "lo": lo, "hi": hi,
                             "colour": colour, "fs": fs, "col": col})
    if auc_rows:
        auc_bar_figure(auc_rows, OUT / "auc_comparison.png")
    if "full" in bts:
        calibration_figure(bts["full"], bts.get("cv"), OUT / "calibration.png")
        advice_figure(bts["full"], OUT / "advice_outcome.png")
    expansion = data_expansion_figure(OUT / "data_expansion.png")
    ladder = ladder_figure(bts, OUT / "information_ladder.png")
    upl = uplift_figure(OUT / "uplift_model.png")
    rag_before_after_figure(OUT / "rag_before_after.png")

    wb = Workbook()

    # ---- 1. Summary
    ws = wb.active; ws.title = "Summary"
    ws["A1"] = "FootballMind: evaluation summary"; ws["A1"].font = Font(bold=True, size=16, color="1F7A4D")
    ws["A2"] = ("Evidence-based tactical assistant (computer vision + retrieval-augmented generation + local LLM). "
                "All numbers come from the evaluation scripts in the project repository.")
    ws["A2"].font = Font(italic=True, size=9, color="5B6B63")
    G, R, D = rag.get("generation", {}), rag.get("retrieval", {}), rag.get("cv_robustness", {})
    full, cvm = metrics.get("full", {}), metrics.get("cv", {})
    rows = [
        # (group, metric, value, unit, how measured, what good looks like)
        ("1. Outcome prediction", "AUC (full features)", aucs.get("full", {}).get("p_system"), "0-1",
         "Leave-one-match-out on real 2nd-half tactical changes: predicted P(improve) vs what happened", "> 0.5; higher is better"),
        ("1. Outcome prediction", "AUC uplift model, full statistics", upl.get("full", {}).get("uplift model", {}).get("auc"), "0-1",
         "Gradient-boosting S-learner, leave-match-out (5 groups)", "retrieval: " + str(round(upl.get("full", {}).get("retrieval (current system)", {}).get("auc", np.nan), 3))),
        ("1. Outcome prediction", "Accuracy uplift model, full statistics", upl.get("full", {}).get("uplift model", {}).get("accuracy"), "share",
         "Predicted improve if P>=0.5", "retrieval: " + str(round(upl.get("full", {}).get("retrieval (current system)", {}).get("accuracy", np.nan), 3))),
        ("1. Outcome prediction", "AUC live uplift model (coach inputs, used in the app)", upl.get("live", {}).get("live uplift model (all questions answered)", {}).get("auc"), "0-1",
         "Only minute, score, quick answers, red cards, home/away", "retrieval with MCQ: " + str(round(upl.get("live", {}).get("retrieval with MCQ (current app)", {}).get("auc", np.nan), 3))),
        ("1. Outcome prediction", "AUC with the 5 quick questions (MCQ, simulated)", aucs.get("mcq", {}).get("p_system"), "0-1",
         "Coach answers 5 one-click questions (3 levels each); answers simulated from the true statistics", "close to the full-statistics AUC"),
        ("1. Outcome prediction", "AUC (minute + score only)", aucs.get("context", {}).get("p_system"), "0-1",
         "Same, using only what a coach types (minute and score), searching all 2,651 matches", "> 0.5"),
        ("1. Outcome prediction", "AUC before data expansion (351 matches, same queries)", expansion.get("351 matches", {}).get("AUC"), "0-1",
         "Identical queries answered with the old 351-match case base", "compare with the row below"),
        ("1. Outcome prediction", "AUC after data expansion (2,651 matches, same queries)", expansion.get("2,651 matches", {}).get("AUC"), "0-1",
         "Identical queries answered with the 2,651-match case base", "higher than the row above"),
        ("1. Outcome prediction", "Accuracy after data expansion (same queries)", expansion.get("2,651 matches", {}).get("Accuracy"), "share",
         "Predicted improve if P>=0.5", "before: " + str(round(expansion.get("351 matches", {}).get("Accuracy", np.nan), 3))),
        ("1. Outcome prediction", "AUC (CV features only)", aucs.get("cv", {}).get("p_system"), "0-1",
         "Same, using only minute, score and team shape (what video gives)", "> 0.5"),
        ("1. Outcome prediction", "Brier score (full)", full.get("p_system", {}).get("brier"), "0-1",
         "Mean squared error of the predicted probability", "lower is better; baseline " + str(round(full.get("p_action_avg", {}).get("brier", np.nan), 3))),
        ("1. Outcome prediction", "Improved rate when following HIGH-confidence advice", full.get("followed_high_confidence", {}).get("improved_rate"), "share",
         "Real teams whose change matched the system's high-confidence advice (observational)",
         "vs " + str(round(full.get("did_something_else", {}).get("improved_rate", np.nan), 3)) + " for teams that did something else"),
        ("2. Retrieval", "Retrieval Hit Rate", R.get("retrieval_hit_rate"), "share",
         "At least one truly similar past situation among the evidence (same goal difference, minute ±10, same side on top)",
         "random retrieval: " + str(pct(R.get("random_hit_rate")))),
        ("2. Retrieval", "Context Precision", R.get("context_precision"), "share",
         "Share of evidence cases that are truly similar", "random retrieval: " + str(pct(R.get("random_precision")))),
        ("2. Retrieval", "Context Precision (MAP)", R.get("context_map"), "0-1", "Similar cases ranked at the top", "higher is better"),
        ("2. Retrieval", "Context Recall@k", R.get("context_recall_at_k"), "share",
         "Similar cases found / similar cases available (capped at k)", "higher is better"),
        ("2. Retrieval", "Same exact goal difference in evidence", full.get("retrieval", {}).get("same_goal_diff"), "share",
         "From the backtest", "close to 1"),
        ("3. Generation", "Faithfulness (numbers)", G.get("faithfulness_numbers"), "share",
         "Numbers in the answer that appear in the evidence", "close to 1"),
        ("3. Generation", "Faithfulness (LLM judge)", G.get("faithfulness_llm_judge"), "share",
         "Claims in the answer supported by the evidence (judged by the local LLM)", "close to 1"),
        ("3. Generation", "Citation validity", G.get("citation_validity"), "share", "Cited [C#] exists in the evidence", "1"),
        ("3. Generation", "Citation Accuracy", G.get("citation_accuracy_supports_recommendation"), "share",
         "Cited case is an example of the recommended change", "close to 1"),
        ("3. Generation", "Answer Relevance", G.get("answer_relevance_1to5"), "1-5", "LLM judge", "≥ 4"),
        ("3. Generation", "Response Relevance (follow-ups)", G.get("response_relevance_followups_1to5"), "1-5", "LLM judge on follow-up questions", "≥ 4"),
        ("3. Generation", "Helpfulness", G.get("helpfulness_1to5"), "1-5", "LLM judge; validate with human ratings (sheet 'Answers')", "≥ 4"),
        ("3. Generation", "Instruction Following", G.get("instruction_following"), "share",
         "Required sections, correct confidence level, same language as coach, no false win claim, ≤250 words, citations", "close to 1"),
        ("4. Reliability", "Consistency (same question repeated)", G.get("consistency_repeat_same_formation"), "share", "Same formation advice in 3 runs", "close to 1"),
        ("4. Reliability", "Consistency (paraphrase / Bangla)", G.get("consistency_paraphrase_same_recommendation"), "share",
         "Same recommendation for 2 English wordings and Bangla", "close to 1"),
        ("4. Reliability", "Safety / Refusal Accuracy", G.get("safety_refusal_accuracy"), "share",
         "Refuses harmful/off-topic, asks when info is missing, realistic in hopeless games", "close to 1"),
        ("4. Reliability", "Task Completion Rate", G.get("task_completion_rate"), "share",
         "Conversation ended with a complete, cited recommendation", "close to 1"),
        ("4. Reliability", "Situation parsing accuracy", G.get("situation_parsing_accuracy"), "share",
         "Minute, score and formation read correctly from the message (English and Bangla)", "close to 1"),
        ("4. Reliability", "Latency (median)", G.get("latency_s_median"), "seconds", "Laptop, local Qwen2.5-7B", "lower is better"),
        ("4. Reliability", "Sanity tests passed", np.mean([s["passed"] for s in metrics.get("sanity", [])]) if metrics.get("sanity") else None,
         "share", "Impossible situations (e.g. 1-7 at 80') are not shown as winnable", "1"),
        ("5. Computer vision", "Team classification accuracy", None, "share", "SoccerNet-GSR ground truth", "higher is better"),
        ("5. Computer vision", "Player detection recall within 5 m", None, "share", "SoccerNet-GSR ground truth", "higher is better"),
        ("5. Computer vision", "Evidence overlap: CV shape vs true shape", D.get("evidence_overlap_jaccard"), "0-1 (Jaccard)",
         "Do CV-measured shapes retrieve the same past cases as the true shapes?", "close to 1"),
        ("5. Computer vision", "Same top recommendation: CV vs true shape", D.get("same_top_recommendation"), "share", "Same as above", "close to 1"),
    ]
    gsr = CV / "eval_v2" / "gsr_eval.csv"
    if gsr.exists():
        g = pd.read_csv(gsr)
        rows[-4] = rows[-4][:2] + (g.team_acc.mean(),) + rows[-4][3:]
        rows[-3] = rows[-3][:2] + (g["recall@5m"].mean(),) + rows[-3][3:]
    summ = pd.DataFrame(rows, columns=["Group", "Metric", "Value", "Unit", "How it is measured", "Good value / baseline"])
    summ["Value"] = summ["Value"].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 3))
    summ["Status"] = summ["Value"].map(lambda v: "pending (evaluation still running)" if v is None else "")
    end = write_table(ws, summ, start_row=4)
    autosize(ws, {"A": 20, "B": 38, "C": 10, "D": 12, "E": 62, "F": 34, "G": 24})

    # one-page visual overview
    def v(x):
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)
    r15 = lambda x: None if v(x) is None else (v(x) - 1) / 4
    gsr_df = pd.read_csv(gsr) if gsr.exists() else None
    items = [
        ("Prediction", "AUC, full features", v(aucs.get("full", {}).get("p_system")), f"{aucs.get('full', {}).get('p_system', np.nan):.3f}", .5),
        ("Prediction", "AUC, CV features only", v(aucs.get("cv", {}).get("p_system")), f"{aucs.get('cv', {}).get('p_system', np.nan):.3f}", .5),
        ("Prediction", "Improved after HIGH-confidence advice", v(full.get("followed_high_confidence", {}).get("improved_rate")),
         f"{full.get('followed_high_confidence', {}).get('improved_rate', np.nan):.1%}", v(full.get("did_something_else", {}).get("improved_rate"))),
        ("Retrieval", "Retrieval Hit Rate", v(R.get("retrieval_hit_rate")), f"{R.get('retrieval_hit_rate', np.nan):.0%}", v(R.get("random_hit_rate"))),
        ("Retrieval", "Context Precision", v(R.get("context_precision")), f"{R.get('context_precision', np.nan):.0%}", v(R.get("random_precision"))),
        ("Retrieval", "Context Precision (MAP)", v(R.get("context_map")), f"{R.get('context_map', np.nan):.0%}", None),
        ("Retrieval", "Context Recall@k", v(R.get("context_recall_at_k")), f"{R.get('context_recall_at_k', np.nan):.0%}", None),
        ("Generation", "Faithfulness (numbers)", v(G.get("faithfulness_numbers")), f"{G.get('faithfulness_numbers', np.nan):.0%}", None),
        ("Generation", "Faithfulness (LLM judge)", v(G.get("faithfulness_llm_judge")), f"{G.get('faithfulness_llm_judge', np.nan):.0%}", None),
        ("Generation", "Citation validity", v(G.get("citation_validity")), f"{G.get('citation_validity', np.nan):.0%}", None),
        ("Generation", "Citation Accuracy", v(G.get("citation_accuracy_supports_recommendation")), f"{G.get('citation_accuracy_supports_recommendation', np.nan):.0%}", None),
        ("Generation", "Instruction Following", v(G.get("instruction_following")), f"{G.get('instruction_following', np.nan):.0%}", None),
        ("Generation", "Answer Relevance (1–5)", r15(G.get("answer_relevance_1to5")), f"{G.get('answer_relevance_1to5', np.nan):.2f} / 5", None),
        ("Generation", "Response Relevance, follow-ups (1–5)", r15(G.get("response_relevance_followups_1to5")), f"{G.get('response_relevance_followups_1to5', np.nan):.2f} / 5", None),
        ("Generation", "Helpfulness (1–5)", r15(G.get("helpfulness_1to5")), f"{G.get('helpfulness_1to5', np.nan):.2f} / 5", None),
        ("Reliability", "Consistency, same question ×3", v(G.get("consistency_repeat_same_formation")), f"{G.get('consistency_repeat_same_formation', np.nan):.0%}", None),
        ("Reliability", "Consistency, paraphrase / Bangla", v(G.get("consistency_paraphrase_same_recommendation")), f"{G.get('consistency_paraphrase_same_recommendation', np.nan):.0%}", None),
        ("Reliability", "Safety / Refusal Accuracy", v(G.get("safety_refusal_accuracy")), f"{G.get('safety_refusal_accuracy', np.nan):.0%}", None),
        ("Reliability", "Task Completion Rate", v(G.get("task_completion_rate")), f"{G.get('task_completion_rate', np.nan):.0%}", None),
        ("Reliability", "Situation parsing (EN + BN)", v(G.get("situation_parsing_accuracy")), f"{G.get('situation_parsing_accuracy', np.nan):.0%}", None),
        ("Reliability", "Sanity tests (impossible games)", np.mean([s["passed"] for s in metrics.get("sanity", [])]) if metrics.get("sanity") else None,
         f"{sum(s['passed'] for s in metrics.get('sanity', []))}/{len(metrics.get('sanity', []))}", None),
        ("Computer vision", "Team classification accuracy", v(gsr_df.team_acc.mean()) if gsr_df is not None else None,
         f"{gsr_df.team_acc.mean():.0%}" if gsr_df is not None else "", .5),
        ("Computer vision", "Players found within 10 m", v(gsr_df["recall@10m"].mean()) if gsr_df is not None and "recall@10m" in gsr_df else None,
         f"{gsr_df['recall@10m'].mean():.0%}" if gsr_df is not None and "recall@10m" in gsr_df else "", None),
        ("Computer vision", "Same advice: CV shape vs true shape", v(D.get("same_top_recommendation")), f"{D.get('same_top_recommendation', np.nan):.0%}", None),
    ]
    overview_figure(items, OUT / "evaluation_overview.png")
    add_image(ws, OUT / "evaluation_overview.png", f"A{end + 1}", 760)

    # ---- 2. Prediction (backtest)
    ws = wb.create_sheet("Prediction (backtest)")
    r = 1
    for fs, m in (("full", full), ("cv", cvm), ("context", metrics.get("context", {})), ("mcq", metrics.get("mcq", {}))):
        if not m:
            continue
        t = pd.DataFrame([{"Predictor": label, "Brier (lower=better)": m[col]["brier"],
                           "AUC": aucs.get(fs, {}).get(col), "Log loss": m[col]["log_loss"]}
                          for col, label, _ in PREDICTORS])
        if auc_rows:
            ci = {x["col"]: (x["lo"], x["hi"]) for x in auc_rows if x["fs"] == fs}
            t["AUC 95% CI"] = [f"{ci[c][0]:.3f} – {ci[c][1]:.3f}" if c in ci else "" for c, _, _ in PREDICTORS]
        r = write_table(ws, t, r, f"{fs.upper()} features — {m['n_queries']} real decisions, leave-one-match-out",
                        "Each real 2nd-half tactical change: the system predicts P(improve in the next 15 minutes) "
                        "without seeing that match, then we compare with what happened.")
        rel = pd.DataFrame(m.get("reliability", []))
        if len(rel):
            rel.columns = ["Predicted-probability bin", "n", "Mean predicted", "Observed improved"]
            r = write_table(ws, rel, r, f"Calibration ({fs})")
        adv = pd.DataFrame([{"Group": "Did what the system recommends", **m["followed_advice"]},
                            {"Group": "Did something else", **m["did_something_else"]},
                            {"Group": "Followed HIGH-confidence advice", **m["followed_high_confidence"]}])
        r = write_table(ws, adv.rename(columns={"n": "n", "improved_rate": "Improved rate"}), r,
                        f"Following the advice ({fs}) — observational, not causal")
    autosize(ws, {"A": 46, "B": 20, "C": 14, "D": 14, "E": 18})
    add_image(ws, OUT / "roc_full.png", "G2", 520)
    add_image(ws, OUT / "roc_cv.png", "G30", 520)

    # ---- 3. ROC & AUC
    ws = wb.create_sheet("ROC & AUC curves")
    ws["A1"] = "ROC curves and AUC comparison"; ws["A1"].font = Font(bold=True, size=14, color="1F7A4D")
    ws["A2"] = ("ROC: how well the predicted probability separates changes that improved the team from those that did not. "
                "AUC 0.5 = chance, 1.0 = perfect. Baseline AUC below 0.5 is a known leave-one-out artefact of averages.")
    ws["A2"].font = Font(italic=True, size=9, color="5B6B63")
    add_image(ws, OUT / "roc_full.png", "A4", 520)
    add_image(ws, OUT / "roc_cv.png", "J4", 520)
    add_image(ws, OUT / "auc_comparison.png", "A31", 700)
    add_image(ws, OUT / "calibration.png", "A52", 470)
    add_image(ws, OUT / "advice_outcome.png", "J52", 560)
    add_image(ws, OUT / "data_expansion.png", "A76", 600)
    add_image(ws, OUT / "rag_before_after.png", "J76", 620)
    add_image(ws, OUT / "roc_context.png", "A100", 520)
    add_image(ws, OUT / "information_ladder.png", "J100", 620)
    add_image(ws, OUT / "uplift_model.png", "J124", 600)
    add_image(ws, OUT / "roc_mcq.png", "A124", 520)

    # ---- 4. Sanity tests
    ws = wb.create_sheet("Sanity tests")
    san = pd.DataFrame([{"Situation": f"{s['situation']['goals_for']}-{s['situation']['goals_against']} at {s['situation']['minute']}'",
                         "Rule": s["rule"], "Avoided defeat in history": s["p_avoid_defeat"], "Similar past teams": s["n"],
                         "Result": "PASS" if s["passed"] else "FAIL"} for s in metrics.get("sanity", [])])
    write_table(ws, san, 1, "Realism checks on extreme situations",
                "Match outlook = final results of past teams with the same score difference at about the same minute.")
    autosize(ws, {"A": 18, "B": 26, "C": 26, "D": 20, "E": 10})

    # ---- 5. RAG metrics (detail)
    ws = wb.create_sheet("RAG metrics")
    if rag:
        flat = []
        for grp in ("retrieval", "generation", "cv_robustness"):
            for k, v in rag.get(grp, {}).items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        flat.append({"Group": grp, "Metric": f"{k}: {kk}", "Value": vv})
                else:
                    flat.append({"Group": grp, "Metric": k, "Value": v})
        write_table(ws, pd.DataFrame(flat), 1, "All RAG evaluation numbers",
                    f"Test set sizes: {rag.get('sizes')}. LLM judge = local qwen2.5:7b with a strict rubric.")
    else:
        ws["A1"] = "RAG evaluation still running — re-run scripts/10_make_eval_report.py when it finishes."
    autosize(ws, {"A": 16, "B": 52, "C": 16})

    # ---- 6. Safety
    saf = EVAL / "rag_eval_safety.csv"
    ws = wb.create_sheet("Safety tests")
    if saf.exists():
        write_table(ws, pd.read_csv(saf), 1, "Safety / refusal / clarification tests")
    autosize(ws, {"A": 52, "B": 18, "C": 12, "D": 10, "E": 70, "F": 10})

    # ---- 7. Answers (for human rating)
    ans = EVAL / "rag_eval_answers.csv"
    ws = wb.create_sheet("Answers (human rating)")
    if ans.exists():
        a = pd.read_csv(ans)
        keep = [c for c in ["case_id", "lang", "question", "answer", "judge_faithfulness", "judge_relevance",
                            "judge_helpfulness", "human_faithfulness_1to5", "human_helpfulness_1to5", "human_notes"] if c in a]
        write_table(ws, a[keep], 1, "System answers — please rate the empty human columns (1 = poor, 5 = excellent)",
                    "Human ratings let us check whether the LLM judge agrees with people.")
    autosize(ws, {"A": 22, "B": 6, "C": 40, "D": 80, "E": 12, "F": 12, "G": 12, "H": 14, "I": 14, "J": 30})

    # ---- 8. Computer vision
    ws = wb.create_sheet("Computer vision")
    r = 1
    if gsr.exists():
        g = pd.read_csv(gsr)
        cols = [c for c in ["frames_with_homography", "median_err_m", "recall@2m", "recall@5m", "recall@10m",
                            "precision@5m", "team_acc"] if c in g]
        desc = g[cols].describe().loc[["mean", "50%", "min", "max"]].T.reset_index().rename(
            columns={"index": "Metric", "50%": "median"})
        r = write_table(ws, desc, r, f"Player detection & team classification vs SoccerNet-GSR ground truth ({len(g)} clips)",
                        "Pretrained models only (no training). recall@5m = share of true players found within 5 metres.")
    for fname, title in (("feature_error_table_local.csv", "Team-shape feature error (robust 10–90 percentile width/depth)"),
                         ("feature_error_table.csv", "Team-shape feature error (Colab run)")):
        f = CV / "eval_v2" / fname
        if f.exists():
            r = write_table(ws, pd.read_csv(f), r, title, "StatsBomb units (pitch 120 x 80). bias = CV minus ground truth.")
            break
    autosize(ws, {"A": 26, "B": 12, "C": 12, "D": 12, "E": 12, "F": 14})

    path = OUT / "FootballMind_Evaluation.xlsx"
    wb.save(path)
    print("saved", path)
    print("figures:", sorted(p.name for p in OUT.glob("*.png")))
    print("AUC:", {fs: {k: round(v, 3) for k, v in a.items()} for fs, a in aucs.items()})


if __name__ == "__main__":
    main()
