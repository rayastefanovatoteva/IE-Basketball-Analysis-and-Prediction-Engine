"""
Feature Engineering Module
Builds the ML feature matrix from the unified long-form DataFrame.
All features are derived exclusively from games played BEFORE the target
game using shift(1) to ensure zero data leakage.

Feature Set:
- team_pts_L5  : Rolling avg points scored (last 5 games)
- team_pts_L10 : Rolling avg points scored (last 10 games)
- opp_pts_L5   : Rolling avg points conceded (last 5 games)
- opp_pts_L10  : Rolling avg points conceded (last 10 games)
- win_rate_L5  : Rolling win rate (last 5 games)
- win_rate_L10 : Rolling win rate (last 10 games)
- pt_diff_L5   : Rolling avg point differential (last 5 games)
- opp_strength : Opponent's own rolling scoring avg (last 5 games)
- is_home      : 1 = home court, 0 = away
- rest_days    : Days since previous game
"""

import numpy as np
import pandas as pd
from typing import Tuple
from data_pipeline.config import SHORT_WINDOW, LONG_WINDOW, MIN_PRIOR_GAMES

# ------------------- Global Feature List -------------------

FEATURES = [
    "team_pts_L5", "team_pts_L10",
    "opp_pts_L5",  "opp_pts_L10",
    "win_rate_L5", "win_rate_L10",
    "pt_diff_L5",  "opp_strength",
    "is_home",     "rest_days",
]

# ------------------- Internal Helpers -------------------

def _roll(s: pd.Series, w: int) -> pd.Series:
    """Computes shifted rolling mean to ensure the current game is excluded."""
    return s.shift(1).rolling(w, min_periods=1).mean()

# ------------------- Feature Construction Core -------------------

def build(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attaches rolling feature columns to the dataframe (one pass per team).
    Returns an enriched copy with bookkeeping columns: 'games_played' and 'has_history'.
    """
    df = df.copy().sort_values(["team", "date"]).reset_index(drop=True)
    parts = []

    for _, grp in df.groupby("team"):
        g = grp.sort_values("date").reset_index(drop=True)

        # Rolling statistics
        g["team_pts_L5"] = _roll(g["team_score"], SHORT_WINDOW)
        g["team_pts_L10"] = _roll(g["team_score"], LONG_WINDOW)
        g["opp_pts_L5"] = _roll(g["opp_score"], SHORT_WINDOW)
        g["opp_pts_L10"] = _roll(g["opp_score"], LONG_WINDOW)
        g["win_rate_L5"] = _roll(g["win"], SHORT_WINDOW)
        g["win_rate_L10"] = _roll(g["win"], LONG_WINDOW)
        g["pt_diff_L5"] = _roll(g["point_diff"], SHORT_WINDOW)
        
        # Temporal features
        g["rest_days"] = g["date"].diff().dt.days.fillna(0).astype(int)
        g["games_played"] = range(len(g))

        parts.append(g)

    out = pd.concat(parts, ignore_index=True)

    # Opponent strength proxy: Merge each team's own scoring average 
    # to serve as their opponent's offensive quality metric
    opp_ref = (
        out[["game_id", "team", "team_pts_L5"]]
        .rename(columns={"team": "opponent", "team_pts_L5": "opp_strength"})
    )
    out = out.merge(opp_ref, on=["game_id", "opponent"], how="left")

    # Impute missing values with column medians (handles first-game rows)
    for col in FEATURES:
        med = out[col].median()
        out[col] = out[col].fillna(0.0 if np.isnan(med) else med)

    out["has_history"] = out["games_played"] >= MIN_PRIOR_GAMES
    
    return out


# ------------------- Data Extraction for ML Models -------------------

def X_y(feat: pd.DataFrame, filter_history: bool = True) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Index]:
    """
    Extracts the feature matrix (X) and target vectors (y) from the dataset.
    
    Returns:
        X       : DataFrame containing model inputs
        y_win   : Series with binary 0/1 win labels
        y_score : Series with team points scored
        y_diff  : Series with point differentials
        idx     : Index of retained rows for alignment
    """
    sub = feat[feat["has_history"]].copy() if filter_history else feat.copy()

    X = sub[FEATURES].copy()
    
    # Clean infinite values and impute remaining NaNs safely (Modern Pandas Syntax)
    X = X.replace([np.inf, -np.inf], np.nan)
    for col in X.columns:
        med = X[col].median()
        X[col] = X[col].fillna(0.0 if np.isnan(med) else med)

    return X, sub["win"], sub["team_score"], sub["point_diff"], sub.index


# ------------------- Execution -------------------

if __name__ == "__main__":
    from data_loader import load_nba
    
    feat = build(load_nba())
    X, yw, ys, yd, _ = X_y(feat)
    
    print("\n--- Feature Matrix Summary ---")
    print(f"Shape       : {X.shape} | Missing Values: {X.isna().sum().sum()}")
    print(f"Win Balance : {yw.value_counts().to_dict()}")
    
    print("\n--- Descriptive Statistics ---")
    print(X.describe().T[["mean", "std", "min", "max"]].round(2))