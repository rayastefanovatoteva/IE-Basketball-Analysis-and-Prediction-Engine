"""
Data Loader Module
Loads and normalizes the NBA and IE University datasets into a unified
long-form schema, ensuring downstream modules work identically on both sources.

Unified Schema:
- game_id
- date
- team
- opponent
- team_score
- opp_score
- is_home
- win
- point_diff
- source
"""

import pandas as pd
from data_pipeline.config import NBA_CSV, IE_CSV

def load_nba() -> pd.DataFrame:
    """
    Parses the NBA 2024-25 schedule CSV.
    Explodes each game row into two rows (one for each team's perspective).
    """
    raw = (
        pd.read_csv(NBA_CSV)
        .assign(date=lambda df: pd.to_datetime(df["Date"], format="%a %b %d %Y"))
        .sort_values("date")
        .reset_index(drop=True)
    )
    raw["game_id"] = raw.index

    # Define column mappings cleanly for readability
    home_cols = {
        "Home Team": "team", 
        "Away Team": "opponent",
        "Home Points": "team_score", 
        "Away Points": "opp_score"
    }
    
    away_cols = {
        "Away Team": "team", 
        "Home Team": "opponent",
        "Away Points": "team_score", 
        "Home Points": "opp_score"
    }
    
    keep_cols = ["game_id", "date", "team", "opponent", "team_score", "opp_score"]

    # Generate perspective subsets
    home = raw.rename(columns=home_cols)[keep_cols].assign(is_home=1)
    away = raw.rename(columns=away_cols)[keep_cols].assign(is_home=0)

    # Concatenate and calculate final metrics
    df = (
        pd.concat([home, away], ignore_index=True)
        .sort_values(["date", "game_id"])
        .reset_index(drop=True)
        .astype({"team_score": int, "opp_score": int})
    )
    
    df["win"] = (df["team_score"] > df["opp_score"]).astype(int)
    df["point_diff"] = df["team_score"] - df["opp_score"]
    df["source"] = "NBA"

    print(f"[NBA Setup] {len(raw):,} games | {df['team'].nunique()} teams | {len(df):,} total rows")
    
    return df


def load_ie() -> pd.DataFrame:
    """
    Parses the IE University basketball CSV.
    Each raw row is already from a single team's perspective.
    """
    raw = (
        pd.read_csv(IE_CSV)
        .assign(
            date=lambda df: pd.to_datetime(df["Date"], dayfirst=True),
            team=lambda df: df["Team"].str.strip(),
            opponent=lambda df: df["Opponent"].str.strip(),
            is_home=lambda df: (df["HomeAway"].str.strip().str.lower() == "home").astype(int),
            win=lambda df: (df["IEWin/Loss"].str.strip().str.lower() == "win").astype(int),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Extract required columns and assign schema variables
    df = raw[["date", "team", "opponent", "is_home", "win"]].copy()
    df["game_id"] = df.index
    df["team_score"] = raw["IEScore"].astype(int)
    df["opp_score"] = raw["OppScore"].astype(int)
    df["point_diff"] = df["team_score"] - df["opp_score"]
    df["source"] = "IE"

    counts = df["team"].value_counts().to_dict()
    print(f"[IE Setup]  {len(df)} games | {df['team'].nunique()} teams | {counts}")
    
    return df


if __name__ == "__main__":
    nba_data = load_nba()
    ie_data = load_ie()
    
    print("\n--- NBA Data Sample ---")
    print(nba_data.head(3).to_string(index=False))
    
    print("\n--- IE Data Sample ---")
    print(ie_data.to_string(index=False))