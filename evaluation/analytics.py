"""
Analytics Module
Provides statistical analysis and performance metrics for sports team data.
"""

import itertools
from typing import Callable, Tuple, Dict, List
import pandas as pd
import numpy as np

# ------------------- Internal Helper Functions -------------------

def _streak(results: List[int], target: int) -> int:
    """Calculates the current consecutive run of a specific outcome (1 or 0)."""
    return sum(1 for _ in itertools.takewhile(lambda x: x == target, reversed(results)))


def _extreme_game(subset: pd.DataFrame, col: str, fn: Callable) -> Tuple[int, str]:
    """Identifies the best or worst game based on point differential."""
    if subset.empty:
        return 0, "N/A"
    
    idx = fn(subset[col])
    r = subset.loc[idx]
    
    label = (
        f"{r['date'].strftime('%d %b %Y')} "
        f"vs {r['opponent']} "
        f"({r['team_score']}–{r['opp_score']})"
    )
    
    return int(r[col]), label


def _split_stats(group: pd.DataFrame) -> Dict:
    """Computes win/loss records and scoring averages for data subsets."""
    if group.empty:
        return {
            "wins": 0, "losses": 0, "record": "0–0",
            "win_rate": 0.0, "avg_scored": 0.0, "avg_allowed": 0.0
        }
    
    w = int(group["win"].sum())
    l = len(group) - w
    
    return {
        "wins": w,
        "losses": l,
        "record": f"{w}–{l}",
        "win_rate": round(w / len(group) * 100, 1),
        "avg_scored": round(group["team_score"].mean(), 1),
        "avg_allowed": round(group["opp_score"].mean(), 1),
    }

# ------------------- Core Public API -------------------

def team_metrics(df: pd.DataFrame, team: str) -> Dict:
    """
    Computes all 15 performance metrics for a specific team.
    Maintains compatibility with the project's data_loader format.
    """
    t = df.loc[df["team"] == team].sort_values("date").reset_index(drop=True)

    if t.empty:
        return {"error": f"Team '{team}' not found."}

    wins = int(t["win"].sum())
    losses = len(t) - wins

    # Venue-based segmentation
    home = t[t["is_home"] == 1]
    away = t[t["is_home"] == 0]
    
    h_stats = _split_stats(home)
    a_stats = _split_stats(away)

    # Performance extremes
    bw_margin, bw_game = _extreme_game(t[t["win"] == 1], "point_diff", lambda s: s.idxmax())
    wl_margin, wl_game = _extreme_game(t[t["win"] == 0], "point_diff", lambda s: s.idxmin())

    results = t["win"].tolist()

    venue_edge = "BALANCED"
    if h_stats["win_rate"] > a_stats["win_rate"]:
        venue_edge = "HOME ADVANTAGE"
    elif a_stats["win_rate"] > h_stats["win_rate"]:
        venue_edge = "AWAY STRONGER"

    return {
        "record": f"{wins}–{losses}",
        "win_rate": f"{wins / len(t) * 100:.1f}%",
        "total_scored": int(t["team_score"].sum()),
        "total_allowed": int(t["opp_score"].sum()),
        "avg_scored": round(t["team_score"].mean(), 1),
        "avg_allowed": round(t["opp_score"].mean(), 1),
        "avg_diff": round(t["point_diff"].mean(), 1),
        "biggest_win": bw_margin,
        "biggest_win_game": bw_game,
        "worst_loss": wl_margin,
        "worst_loss_game": wl_game,
        "win_streak": _streak(results, 1),
        "loss_streak": _streak(results, 0),
        "home_record": h_stats["record"],
        "away_record": a_stats["record"],
        "home_win_rate": h_stats["win_rate"],
        "away_win_rate": a_stats["win_rate"],
        
        # Meta-data for internal reporting
        "_wins": wins,
        "_losses": losses,
        "_total_games": len(t),
        "_home_avg_scored": h_stats["avg_scored"],
        "_home_avg_allowed": h_stats["avg_allowed"],
        "_away_avg_scored": a_stats["avg_scored"],
        "_away_avg_allowed": a_stats["avg_allowed"],
        "_venue_edge": venue_edge,
        "_win_rate_raw": wins / len(t),
    }


def all_team_metrics(df: pd.DataFrame) -> Dict[str, Dict]:
    """Returns a dictionary containing metrics for every unique team in the dataset."""
    return {team: team_metrics(df, team) for team in sorted(df["team"].unique())}

# ------------------- Console Reporting Logic -------------------

def format_report(m: Dict) -> str:
    """Standardizes the visual output for individual team reports."""
    if "error" in m:
        return m["error"]

    diff_sign = "+" if m["avg_diff"] >= 0 else ""
    team_label = m.get('_team', 'TEAM').upper()
    
    # Multiline f-string is much cleaner than concatenating with \n manually
    report = f"""
{'='*60}
PERFORMANCE REPORT: {team_label}
{'='*60}
Record & Efficiency
  Overall Record      : {m['record']} ({m['_total_games']} games)
  Win Rate            : {m['win_rate']}

Scoring Analysis
  Total Pts Scored    : {m['total_scored']}
  Total Pts Allowed   : {m['total_allowed']}
  Average PPG         : {m['avg_scored']} pts
  Average PAPG        : {m['avg_allowed']} pts
  Avg Differential    : {diff_sign}{m['avg_diff']} pts

Highs & Lows
  Biggest Win         : +{m['biggest_win']} pts ({m['biggest_win_game']})
  Worst Loss          : {m['worst_loss']} pts ({m['worst_loss_game']})

Current Streaks
  Win Streak          : {m['win_streak']} game(s)
  Loss Streak         : {m['loss_streak']} game(s)

Venue Splits
  Home                : {m['home_record']} ({m['home_win_rate']}%)
  Away                : {m['away_record']} ({m['away_win_rate']}%)
  Venue Advantage     : {m['_venue_edge']}
{'='*60}
"""
    return report


def print_team_report(df: pd.DataFrame, team: str) -> None:
    """Calculates and displays a detailed report for a single team."""
    m = team_metrics(df, team)
    m["_team"] = team
    print(format_report(m))


def print_all_reports(df: pd.DataFrame) -> None:
    """Iterates through all teams and prints individual reports."""
    for team in sorted(df["team"].unique()):
        print_team_report(df, team)


# ------------------- Comparative Analysis -------------------

_COMPARISON_METRICS = [
    ("Overall Record",         "record",        ""),
    ("Win Rate",               "win_rate",      ""),
    ("Total Points Scored",    "total_scored",  " pts"),
    ("Total Points Allowed",   "total_allowed", " pts"),
    ("Avg Points Scored",      "avg_scored",    " pts"),
    ("Avg Points Allowed",     "avg_allowed",   " pts"),
    ("Avg Point Differential", "avg_diff",      " pts"),
    ("Biggest Win (margin)",   "biggest_win",   " pts"),
    ("Worst Loss (margin)",    "worst_loss",    " pts"),
    ("Current Win Streak",     "win_streak",    " game(s)"),
    ("Current Loss Streak",    "loss_streak",   " game(s)"),
    ("Home Record",            "home_record",   ""),
    ("Away Record",            "away_record",   ""),
    ("Home Win Rate",          "home_win_rate", "%"),
    ("Away Win Rate",          "away_win_rate", "%"),
]


def men_vs_women(ie_df: pd.DataFrame) -> Dict:
    """Produces comparative data structures between Men's and Women's teams."""
    m = team_metrics(ie_df, "Men")
    w = team_metrics(ie_df, "Women")

    rows = []
    for label, key, unit in _COMPARISON_METRICS:
        rows.append({
            "Metric": label,
            "Men":    f"{m.get(key, 'N/A')}{unit}",
            "Women":  f"{w.get(key, 'N/A')}{unit}",
        })

    better_wr = "Women" if w["_win_rate_raw"] > m["_win_rate_raw"] else "Men"
    more_pts  = "Men"   if m["avg_scored"]  > w["avg_scored"]  else "Women"
    tighter_d = "Women" if w["avg_allowed"] < m["avg_allowed"] else "Men"

    summary = (
        f"The IE {better_wr} team leads in win rate. "
        f"The {more_pts} team leads in scoring per game, "
        f"while the {tighter_d} team shows superior defensive metrics."
    )

    return {"men": m, "women": w, "rows": rows, "summary": summary}


def print_comparison(ie_df: pd.DataFrame) -> None:
    """Displays a side-by-side comparison table of all metrics."""
    res = men_vs_women(ie_df)
    if "error" in res:
        print(res["error"])
        return

    print(f"\n{'='*70}")
    print("IE UNIVERSITY COMPARATIVE ANALYSIS: MEN vs WOMEN")
    print(f"{'='*70}")
    print(f"{'Metric':<30} {'Men':>18} {'Women':>18}")
    print(f"{'-'*68}")
    
    for row in res["rows"]:
        print(f"{row['Metric']:<30} {row['Men']:>18} {row['Women']:>18}")
    
    print(f"{'='*70}")
    print(f"\nSUMMARY:\n{res['summary']}\n")


if __name__ == "__main__":
    from data_loader import load_ie, load_nba
    
    ie_data = load_ie()
    nba_data = load_nba()
    
    print_all_reports(ie_data)
    print_comparison(ie_data)
    print_team_report(nba_data, "Boston Celtics")