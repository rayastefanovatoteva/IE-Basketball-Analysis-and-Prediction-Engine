import os
import warnings
from typing import Dict, List, Any
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for file generation
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from data_pipeline.config import OUTPUT_DIR
from evaluation.analytics import team_metrics

"""
Visualization Module
Generates six publication-quality figures and saves them to the outputs directory.
"""

warnings.filterwarnings("ignore")

# ------------------- Style Constants & Mappings -------------------

C = {
    "Men": "#1a5276", 
    "Women": "#922b21", 
    "nba": "#2e86c1"
}
BG = "#f8f9fa"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.grid": True,
    "grid.color": "#dee2e6",
    "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

_LABEL_MAP = {
    "team_pts_L5"  : "Pts Scored (L5)",
    "team_pts_L10" : "Pts Scored (L10)",
    "opp_pts_L5"   : "Pts Conceded (L5)",
    "opp_pts_L10"  : "Pts Conceded (L10)",
    "win_rate_L5"  : "Win Rate (L5)",
    "win_rate_L10" : "Win Rate (L10)",
    "pt_diff_L5"   : "Pt Differential (L5)",
    "opp_strength" : "Opponent Strength",
    "is_home"      : "Home Court",
    "rest_days"    : "Rest Days",
}

# ------------------- Internal Helpers -------------------

def _save(fig, name: str) -> str:
    """Helper to save matplotlib figures to the centralized output directory."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

# ------------------- Plotting Functions -------------------

def plot_score_timeline(ie_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    fig.suptitle(
        "IE University Basketball — Score Timeline",
        fontsize=15, fontweight="bold", y=1.01
    )

    for ax, team in zip(axes, ["Men", "Women"]):
        t = (
            ie_df[ie_df["team"] == team]
            .sort_values("date")
            .reset_index(drop=True)
        )
        x = range(len(t))

        ax.fill_between(x, t["team_score"], alpha=0.18, color=C[team])
        ax.plot(x, t["team_score"], "o-",  color=C[team],  lw=2, label="IE Score", zorder=3)
        ax.plot(x, t["opp_score"],  "s--", color="#7f8c8d", lw=1.5, label="Opp Score", zorder=3)

        for i, row in t.iterrows():
            clr = "#27ae60" if row["win"] else "#e74c3c"
            ax.axvspan(i - 0.45, i + 0.45, alpha=0.07, color=clr)
            ax.annotate(
                "W" if row["win"] else "L",
                (i, max(row["team_score"], row["opp_score"]) + 2),
                ha="center", fontsize=8, fontweight="bold", color=clr
            )

        xlabels = [f"{r['date'].strftime('%d %b')}\nvs {r['opponent'][:10]}" for _, r in t.iterrows()]
        ax.set_xticks(list(x))
        ax.set_xticklabels(xlabels, fontsize=7, rotation=35, ha="right")
        ax.set_ylabel("Points")
        ax.set_title(f"IE {team}", fontweight="bold", color=C[team])
        ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    return _save(fig, "ie_score_timeline.png")


def plot_rolling_win_rate(ie_df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_title("IE University — Rolling Win Rate (3-game window)", fontweight="bold")

    for team in ["Men", "Women"]:
        t = (
            ie_df[ie_df["team"] == team]
            .sort_values("date")
            .reset_index(drop=True)
        )
        wr = t["win"].rolling(3, min_periods=1).mean() * 100
        x = range(len(t))
        
        ax.plot(x, wr, "o-", label=f"IE {team}", color=C[team], lw=2)
        ax.fill_between(x, wr, alpha=0.1, color=C[team])

    ax.axhline(50, color="gray", ls="--", lw=1, label="50% break-even")
    ax.set_ylim(0, 110)
    ax.set_xlabel("Game number")
    ax.set_ylabel("Win Rate (%)")
    ax.legend()
    
    plt.tight_layout()
    return _save(fig, "ie_rolling_win_rate.png")


def plot_men_vs_women(ie_df: pd.DataFrame) -> str:
    mm = team_metrics(ie_df, "Men")
    wm = team_metrics(ie_df, "Women")

    cats = {
        "Win Rate (%)":       (mm["_win_rate_raw"] * 100, wm["_win_rate_raw"] * 100),
        "Avg Pts Scored":     (mm["avg_scored"],          wm["avg_scored"]),
        "Avg Pts Allowed":    (mm["avg_allowed"],         wm["avg_allowed"]),
        "Home Win Rate (%)":  (mm["home_win_rate"],       wm["home_win_rate"]),
        "Away Win Rate (%)":  (mm["away_win_rate"],       wm["away_win_rate"]),
    }

    labels = list(cats.keys())
    mv = [v[0] for v in cats.values()]
    wv = [v[1] for v in cats.values()]
    x = np.arange(len(labels))
    bw = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - bw/2, mv, bw, label="Men",   color=C["Men"],   alpha=0.85)
    b2 = ax.bar(x + bw/2, wv, bw, label="Women", color=C["Women"], alpha=0.85)
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Value")
    ax.set_title("IE University — Men vs Women Key Metrics", fontweight="bold")
    ax.legend()

    for bar_grp, clr in [(b1, C["Men"]), (b2, C["Women"])]:
        for b in bar_grp:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.5, 
                f"{b.get_height():.1f}",
                ha="center", va="bottom", fontsize=8,
                color=clr, fontweight="bold"
            )
            
    plt.tight_layout()
    return _save(fig, "ie_men_vs_women.png")


def plot_home_away_heatmap(ie_df: pd.DataFrame) -> str:
    teams = ["Men", "Women"]
    data = {t: team_metrics(ie_df, t) for t in teams}

    matrix = np.array([
        [data[t]["home_win_rate"],     data[t]["away_win_rate"],
         data[t]["_home_avg_scored"],  data[t]["_away_avg_scored"],
         data[t]["_home_avg_allowed"], data[t]["_away_avg_allowed"]]
        for t in teams
    ])
    
    cols = [
        "Home Win %", "Away Win %",
        "Home Avg Scored", "Away Avg Scored",
        "Home Avg Allowed", "Away Avg Allowed"
    ]

    fig, ax = plt.subplots(figsize=(12, 3))
    sns.heatmap(
        matrix, annot=True, fmt=".1f",
        xticklabels=cols, yticklabels=teams,
        cmap="YlOrRd", linewidths=0.5, ax=ax,
        annot_kws={"size": 11, "weight": "bold"}
    )
    ax.set_title("IE University — Home vs Away Performance Heatmap", fontweight="bold")
    
    plt.tight_layout()
    return _save(fig, "ie_home_away_heatmap.png")


def plot_feature_importance(train_metrics: Dict[str, Any]) -> str:
    fi = train_metrics.get("feature_imp", {})
    if not fi:
        return ""

    labels = [_LABEL_MAP.get(k, k) for k in fi.keys()]
    values = list(fi.values())
    colors = [C["nba"]] * len(labels)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(labels[::-1], values[::-1], color=colors[::-1], alpha=0.85)
    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title("NBA Model — Feature Importances (Win/Loss Classifier)", fontweight="bold")
    
    for i, val in enumerate(values[::-1]):
        ax.text(val + 0.001, i, f"{val:.4f}", va="center", fontsize=9)
        
    plt.tight_layout()
    return _save(fig, "nba_feature_importance.png")


def plot_loocv_scatter(loocv: Dict[str, Any]) -> str:
    det = loocv.get("details", [])
    if not det:
        return ""
        
    df = pd.DataFrame(det)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "IE University — LOOCV: Predicted vs Actual",
        fontsize=14, fontweight="bold"
    )

    pairs = [
        (axes[0], "actual_score", "pred_score",  "Score"),
        (axes[1], "actual_diff",  "pred_diff",   "Point Differential"),
    ]
    
    for ax, xc, yc, title in pairs:
        for _, row in df.iterrows():
            clr = C.get(row["team"], "#333")
            mrk = "o" if row["correct"] == "✓" else "X"
            ax.scatter(row[xc], row[yc], c=clr, marker=mrk, s=80, alpha=0.85, zorder=3)

        lo = min(df[xc].min(), df[yc].min()) - 5
        hi = max(df[xc].max(), df[yc].max()) + 5
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        
        if "diff" in xc:
            ax.axhline(0, color="gray", lw=0.7, ls=":")
            ax.axvline(0, color="gray", lw=0.7, ls=":")

        ax.set_xlabel(f"Actual {title}")
        ax.set_ylabel(f"Predicted {title}")
        ax.set_title(title)

        legend = [
            mpatches.Patch(color=C["Men"],   label="Men"),
            mpatches.Patch(color=C["Women"], label="Women"),
            mpatches.Patch(color="none",     label="● correct | ✕ wrong"),
        ]
        ax.legend(handles=legend, fontsize=8)

    plt.tight_layout()
    return _save(fig, "loocv_scatter.png")

# ------------------- Batch Runner -------------------

def generate_all(ie_df: pd.DataFrame, train_metrics: Dict[str, Any], loocv: Dict[str, Any]) -> List[str]:
    """Generate all six charts, save them, and return their file paths."""
    print("\n[Plots] Generating charts...")
    
    tasks = [
        (plot_score_timeline,     (ie_df,),            "Score timeline"),
        (plot_rolling_win_rate,   (ie_df,),            "Rolling win rate"),
        (plot_men_vs_women,       (ie_df,),            "Men vs Women bars"),
        (plot_home_away_heatmap,  (ie_df,),            "Home/Away heatmap"),
        (plot_feature_importance, (train_metrics,),    "Feature importances"),
        (plot_loocv_scatter,      (loocv,),            "LOOCV scatter"),
    ]
    
    paths = []
    for fn, args, label in tasks:
        p = fn(*args)
        if p:
            paths.append(p)
            print(f"  [+] {label}")
            
    return paths