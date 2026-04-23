from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data_pipeline.data_loader import load_nba, load_ie
from evaluation.analytics import team_metrics, men_vs_women
from ml_engine.model import PredictionEngine
from ml_engine.university import UniversityPredictor
from data_pipeline.features import build, FEATURES


st.set_page_config(
    page_title="Basketball Analytics & Prediction Engine",
    page_icon="🏀",
    layout="centered",
)


@st.cache_data(show_spinner=False)
def get_nba_data() -> pd.DataFrame:
    return load_nba()


@st.cache_data(show_spinner=False)
def get_ie_data() -> pd.DataFrame:
    return load_ie()


@st.cache_data(show_spinner=False)
def get_feature_rows(ie_df: pd.DataFrame) -> pd.DataFrame:
    return build(ie_df)


@st.cache_resource(show_spinner=False)
def get_engine() -> PredictionEngine:
    engine = PredictionEngine()
    try:
        engine.load()
    except FileNotFoundError:
        nba_df = get_nba_data()
        engine.train(nba_df, verbose=False)
    return engine


@st.cache_resource(show_spinner=False)
def get_university_predictor() -> UniversityPredictor:
    engine = get_engine()
    predictor = UniversityPredictor(engine)
    predictor.fit(get_ie_data())
    return predictor


@st.cache_data(show_spinner=False)
def get_loocv_results() -> dict:
    predictor = get_university_predictor()
    return predictor.loocv(get_ie_data())


def metric_value(m: Dict[str, Any], key: str) -> Any:
    return m.get(key, "N/A")


def render_kpis(metrics: Dict[str, Any], team_name: str) -> None:
    st.subheader(f"{team_name} Team Overview")

    c1, c2 = st.columns(2)
    c1.metric("Record", metric_value(metrics, "record"))
    c2.metric("Win Rate", metric_value(metrics, "win_rate"))

    c3, c4 = st.columns(2)
    c3.metric("Average Points Scored", metric_value(metrics, "avg_scored"))
    c4.metric("Average Points Allowed", metric_value(metrics, "avg_allowed"))

    c5, c6 = st.columns(2)
    c5.metric("Average Point Differential", metric_value(metrics, "avg_diff"))
    c6.metric("Biggest Win", metric_value(metrics, "biggest_win"))

    c7, c8 = st.columns(2)
    c7.metric("Worst Loss", metric_value(metrics, "worst_loss"))
    c8.metric(
        "Home | Away Record",
        f"{metric_value(metrics, 'home_record')} | {metric_value(metrics, 'away_record')}",
    )


def build_team_feature_snapshot(team: str, ie_df: pd.DataFrame) -> pd.DataFrame:
    feat = get_feature_rows(ie_df)
    team_rows = feat[feat["team"] == team].sort_values("date")
    if team_rows.empty:
        return pd.DataFrame()

    last = team_rows.iloc[-1]
    snap = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Value": [last.get(col) for col in FEATURES],
        }
    )
    return snap


def build_comparison_summary(comparison: dict) -> str:
    rows = comparison.get("rows", [])
    if not rows:
        return "The comparison highlights differences between the two IE University teams."

    cmp_df = pd.DataFrame(rows)

    team_col = next((c for c in cmp_df.columns if str(c).lower() == "team"), None)
    if team_col is None:
        return "The comparison highlights differences between the two IE University teams."

    men_row = cmp_df[cmp_df[team_col].astype(str).str.lower().str.contains("men", na=False)]
    women_row = cmp_df[cmp_df[team_col].astype(str).str.lower().str.contains("women", na=False)]

    if men_row.empty or women_row.empty:
        return "The comparison highlights differences between the two IE University teams."

    men_row = men_row.iloc[0]
    women_row = women_row.iloc[0]

    parts = []

    if float(women_row["win_rate"]) > float(men_row["win_rate"]):
        parts.append("Women’s team has a higher win rate.")
    else:
        parts.append("Men’s team has a higher win rate.")

    if float(men_row["avg_scored"]) > float(women_row["avg_scored"]):
        parts.append("Men’s team is stronger offensively.")
    else:
        parts.append("Women’s team is stronger offensively.")

    if float(women_row["avg_allowed"]) < float(men_row["avg_allowed"]):
        parts.append("Women’s team has better defense.")
    else:
        parts.append("Men’s team has better defense.")

    return " ".join(parts)


st.title("🏀 Basketball Analytics & Prediction Engine")

nba_df = get_nba_data()
ie_df = get_ie_data()
engine = get_engine()
predictor = get_university_predictor()
comparison = men_vs_women(ie_df)
loocv_results = get_loocv_results()

st.markdown("### Matchup Controls")

selected_team = st.selectbox("IE Team", sorted(ie_df["team"].unique().tolist()))
opponent_name = st.text_input("Next Opponent", "Next Opponent")
venue_label = st.radio("Venue", ["Home", "Away"], horizontal=True)
rest_days = st.slider("Rest Days", 1, 14, 7)

is_home = 1 if venue_label == "Home" else 0

prediction = predictor.predict_next_game(
    team=selected_team,
    opponent=opponent_name,
    is_home=is_home,
    ie_df=ie_df,
    rest_days=rest_days,
)

selected_metrics = team_metrics(ie_df, selected_team)

st.markdown("---")

# Prediction Engine
st.subheader("Prediction Engine")

p1, p2 = st.columns(2)
p1.metric("Predicted Result", prediction["predicted_result"])
p2.metric("Win Probability", f"{prediction['win_probability']}%")

p3, p4 = st.columns(2)
p3.metric("Expected Score", f"{prediction['exp_score']} - {prediction['exp_opp_score']}")
p4.metric("Point Differential", f"{prediction['exp_diff']:+.1f}")

st.markdown("---")

# Model Breakdown
st.subheader("Model Breakdown")

breakdown = pd.DataFrame(
    [
        ("Team", prediction["team"]),
        ("Opponent", prediction["opponent"]),
        ("Venue", prediction["venue"]),
        ("Expected Team Score", prediction["exp_score"]),
        ("Expected Opponent Score", prediction["exp_opp_score"]),
        ("Expected Point Differential", prediction["exp_diff"]),
        ("Bias Correction: Score", prediction["bias_score"]),
        ("Bias Correction: Differential", prediction["bias_diff"]),
    ],
    columns=["Metric", "Value"],
)
st.dataframe(breakdown, use_container_width=True, hide_index=True)

st.markdown("---")

# Match Summary
st.subheader("Match Summary")

snapshot_summary = pd.DataFrame(
    [
        ("Team", selected_team),
        ("Opponent", opponent_name),
        ("Venue", venue_label),
        ("Rest Days", rest_days),
        ("Record", metric_value(selected_metrics, "record")),
        ("Win Rate", metric_value(selected_metrics, "win_rate")),
        ("Avg Points Scored", metric_value(selected_metrics, "avg_scored")),
        ("Avg Points Allowed", metric_value(selected_metrics, "avg_allowed")),
        ("Predicted Result", prediction["predicted_result"]),
        ("Win Probability", f"{prediction['win_probability']}%"),
    ],
    columns=["Metric", "Value"],
)
st.dataframe(snapshot_summary, use_container_width=True, hide_index=True)

st.markdown("---")

# Model Performance
st.subheader("Model Performance")

m1, m2 = st.columns(2)
m1.metric("NBA Accuracy", f"{engine.metrics.get('accuracy', 'N/A')}%")
m2.metric("IE Accuracy", f"{loocv_results['accuracy']}%")

st.markdown("---")

# Team Overview
render_kpis(selected_metrics, selected_team)

st.markdown("---")

# Game Log
st.subheader("Game Log")

team_log = ie_df[ie_df["team"] == selected_team]
st.dataframe(team_log, use_container_width=True)

st.markdown("---")

# Comparison
st.subheader("Men vs Women Comparison")

cmp_df = pd.DataFrame(comparison["rows"])
st.dataframe(cmp_df, use_container_width=True)
st.write(build_comparison_summary(comparison))