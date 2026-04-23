"""
Report Generation Module
Assembles the final self-contained HTML report from computed metrics,
LOOCV results, predictions, and chart images.
All chart images are base64-encoded so the HTML file has zero dependencies.
"""

import os
import base64
from datetime import datetime
from data_pipeline.config import OUTPUT_DIR

# ------------------- Constants & Mappings -------------------

# Local label map for HTML (replicated here to avoid circular imports with plots.py)
_LABEL_MAP_REP = {
    "team_pts_L5"  : "Pts Scored (Last 5)",
    "team_pts_L10" : "Pts Scored (Last 10)",
    "opp_pts_L5"   : "Pts Conceded (Last 5)",
    "opp_pts_L10"  : "Pts Conceded (Last 10)",
    "win_rate_L5"  : "Win Rate (Last 5)",
    "win_rate_L10" : "Win Rate (Last 10)",
    "pt_diff_L5"   : "Pt Differential (Last 5)",
    "opp_strength" : "Opponent Strength",
    "is_home"      : "Home Court Advantage",
    "rest_days"    : "Days of Rest",
}

# ------------------- HTML Building Blocks -------------------

def _img(path: str, alt: str = "", w: str = "100%") -> str:
    """Encodes an image to base64 and returns an HTML img tag."""
    if not path or not os.path.exists(path):
        return ""
    
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
        
    return (
        f'<img src="data:image/png;base64,{b64}" alt="{alt}" '
        f'style="width:{w};border-radius:8px;margin:12px 0;">'
    )


def _card(label: str, value: str, color: str = "#1a5276") -> str:
    """Generates a styled HTML metric card."""
    return f"""
    <div class="card" style="border-top:4px solid {color}">
        <div class="card-val" style="color:{color}">{value}</div>
        <div class="card-lbl">{label}</div>
    </div>"""


def _cards(*args) -> str:
    """Wraps multiple cards in a CSS grid container."""
    return f'<div class="cards-grid">{"".join(args)}</div>'


def _section(title: str, body: str, icon: str = "📊") -> str:
    """Generates an HTML section with a title and icon."""
    return f"""
    <div class="section">
        <h2>{icon} {title}</h2>
        {body}
    </div>"""


def _metrics_table_15(rows: list) -> str:
    """Renders the 15-metric comparison table with numbered rows."""
    body = ""
    for i, r in enumerate(rows):
        bg = "#f8f9fa" if i % 2 == 0 else "#ffffff"
        body += (
            f"<tr style='background:{bg}'>"
            f"<td class='tl'>{r['Metric']}</td>"
            f"<td class='tc men'>{r['Men']}</td>"
            f"<td class='tc women'>{r['Women']}</td>"
            f"</tr>"
        )
        
    return f"""
    <table class="cmp-table">
        <thead>
            <tr>
                <th class="tl">Metric</th>
                <th class="tc">🏀 Men</th>
                <th class="tc">🏀 Women</th>
            </tr>
        </thead>
        <tbody>{body}</tbody>
    </table>"""


def _loocv_table(details: list) -> str:
    """Generates the Leave-One-Out Cross-Validation results table."""
    body = ""
    for d in details:
        ok_c = "#27ae60" if d["correct"] == "✓" else "#e74c3c"
        tc   = "#1a5276"  if d["team"] == "Men" else "#922b21"
        
        body += (
            f"<tr>"
            f"<td style='color:{tc};font-weight:600'>{d['team']}</td>"
            f"<td>{d['date']}</td>"
            f"<td>{d['opponent'][:22]}</td>"
            f"<td class='tc'>{d['actual_result']}</td>"
            f"<td class='tc'>{d['pred_result']}</td>"
            f"<td class='tc' style='color:{ok_c};font-weight:700'>{d['correct']}</td>"
            f"<td class='tc'>{d['actual_score']}</td>"
            f"<td class='tc'>{d['pred_score']}</td>"
            f"</tr>"
        )
        
    return f"""
    <table class="loocv-table">
        <thead>
            <tr>
                <th>Team</th><th>Date</th><th>Opponent</th>
                <th class="tc">Actual</th><th class="tc">Predicted</th>
                <th class="tc">OK?</th>
                <th class="tc">Actual Sc.</th><th class="tc">Pred Sc.</th>
            </tr>
        </thead>
        <tbody>{body}</tbody>
    </table>"""


def _pred_box(p: dict, color: str) -> str:
    """Generates a prediction output box for a specific team."""
    sign = "+" if p["exp_diff"] >= 0 else ""
    rc   = "#27ae60" if p["predicted_result"] == "Win" else "#e74c3c"
    
    return f"""
    <div class="pred-box" style="border-top:5px solid {color}">
        <h3 style="color:{color};margin:0 0 14px">IE {p['team']} Team</h3>
        <p><b>Opponent :</b> {p['opponent']}</p>
        <p><b>Venue    :</b> {p['venue']}</p>
        <div class="pred-grid">
            <div class="pred-card">
                <div class="pval" style="color:{rc}">{p['predicted_result']}</div>
                <div class="plbl">Predicted Result</div>
            </div>
            <div class="pred-card">
                <div class="pval" style="color:{color}">{p['win_probability']}%</div>
                <div class="plbl">Win Probability</div>
            </div>
            <div class="pred-card">
                <div class="pval">{p['exp_score']} – {p['exp_opp_score']}</div>
                <div class="plbl">Expected Score</div>
            </div>
            <div class="pred-card">
                <div class="pval" style="color:{rc}">{sign}{p['exp_diff']}</div>
                <div class="plbl">Expected Margin (pts)</div>
            </div>
        </div>
        <p class="note">Bias correction applied: score {p['bias_score']:+.1f} pts,
        margin {p['bias_diff']:+.1f} pts</p>
    </div>"""


def _team_cards_block(m: dict, color: str) -> str:
    """Generates a grid of metric cards for a specific team."""
    sign = "+" if m["avg_diff"] >= 0 else ""
    
    cards_html = _cards(
        _card("Overall Record",        m["record"],                  color),
        _card("Win Rate",              m["win_rate"],                color),
        _card("Total Pts Scored",      str(m["total_scored"]),       color),
        _card("Total Pts Allowed",     str(m["total_allowed"]),      color),
        _card("Avg Pts Scored",        f"{m['avg_scored']} pts",     color),
        _card("Avg Pts Allowed",       f"{m['avg_allowed']} pts",    color),
        _card("Avg Pt Differential",   f"{sign}{m['avg_diff']} pts", color),
        _card("Biggest Win",           f"+{m['biggest_win']} pts",   "#27ae60"),
        _card("Worst Loss",            f"{m['worst_loss']} pts",     "#e74c3c"),
        _card("Win Streak",            f"{m['win_streak']} game(s)", color),
        _card("Loss Streak",           f"{m['loss_streak']} game(s)", "#e74c3c"),
        _card("Home Record",           m["home_record"],             color),
        _card("Away Record",           m["away_record"],             color),
        _card("Home Win Rate",         f"{m['home_win_rate']}%",     color),
        _card("Away Win Rate",         f"{m['away_win_rate']}%",     color),
    )
    
    return cards_html + f"""
    <p class="metric-note">
        <b>Biggest Win:</b> {m['biggest_win_game']}<br>
        <b>Worst Loss:</b>  {m['worst_loss_game']}<br>
        <b>Venue Edge:</b>  {m['_venue_edge']}
    </p>"""


# ------------------- Main HTML Report Builder -------------------

CSS = """
* { box-sizing: border-box; }
body { font-family:'Segoe UI',Arial,sans-serif; background:#f0f2f5; color:#2c3e50; margin:0; padding:24px; }
.container { max-width:1120px; margin:auto; }
h1 { text-align:center; color:#fff; background:linear-gradient(135deg,#1a5276,#2e86c1); padding:30px; border-radius:12px; margin-bottom:8px; font-size:26px; }
.subtitle { text-align:center; color:#666; font-size:13px; margin-bottom:28px; }
.section { background:#fff; border-radius:12px; padding:26px; box-shadow:0 2px 10px rgba(0,0,0,.07); margin:20px 0; }
.section h2 { color:#2c3e50; border-bottom:2px solid #ecf0f1; padding-bottom:8px; margin-top:0; }
.cards-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:12px; }
.card { background:#fff; border-radius:10px; padding:14px 16px; text-align:center; box-shadow:0 2px 8px rgba(0,0,0,.08); }
.card-val { font-size:20px; font-weight:700; }
.card-lbl { font-size:11px; color:#666; margin-top:4px; }
.metric-note { font-size:13px; color:#555; margin-top:14px; line-height:1.7; }
.cmp-table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
.cmp-table thead tr { background:#2c3e50; color:#fff; }
.cmp-table th, .cmp-table td { padding:10px 14px; }
.tl { text-align:left; }
.tc { text-align:center; }
.men   { color:#1a5276; font-weight:600; }
.women { color:#922b21; font-weight:600; }
.loocv-table { width:100%; border-collapse:collapse; font-size:12px; margin-top:8px; }
.loocv-table thead tr { background:#2c3e50; color:#fff; }
.loocv-table th, .loocv-table td { padding:7px 10px; }
.fi-table { border-collapse:collapse; font-size:13px; max-width:420px; }
.fi-table thead tr { background:#2e86c1; color:#fff; }
.fi-table th, .fi-table td { padding:8px 12px; }
.pred-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-top:14px; }
.pred-box { background:#fff; border-radius:10px; padding:22px; box-shadow:0 2px 10px rgba(0,0,0,.1); }
.pred-card { background:#f8f9fa; border-radius:8px; padding:12px 10px; text-align:center; }
.pval { font-size:20px; font-weight:700; color:#2c3e50; }
.plbl { font-size:10px; color:#666; margin-top:4px; }
.note { font-size:11px; color:#888; margin-top:12px; }
.preds-wrap { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
table { border-radius:8px; overflow:hidden; }
@media(max-width:720px){
  .pred-grid { grid-template-columns:repeat(2,1fr); }
  .preds-wrap { grid-template-columns:1fr; }
}
"""


def generate(
    men_m: dict, women_m: dict, comparison: dict,
    nba_metrics: dict, loocv: dict,
    men_pred: dict, women_pred: dict,
    chart_paths: list,
) -> str:
    """Assembles the final HTML report and writes it to disk."""
    now  = datetime.now().strftime("%d %B %Y, %H:%M")
    cmap = {os.path.basename(p): p for p in chart_paths if p}

    # Analytics Section
    analytics_body = (
        "<h3 style='color:#1a5276;margin-bottom:16px'>🏀 Men's Team — All 15 Metrics</h3>"
        + _team_cards_block(men_m, "#1a5276")
        + "<h3 style='color:#922b21;margin:28px 0 16px'>🏀 Women's Team — All 15 Metrics</h3>"
        + _team_cards_block(women_m, "#922b21")
    )

    # NBA Model Section
    fi_rows = "".join(
        f"<tr><td>{i+1}. {_LABEL_MAP_REP.get(f, f)}</td>"
        f"<td style='text-align:right'>{v:.4f}</td></tr>"
        for i, (f, v) in enumerate(list(nba_metrics.get("feature_imp", {}).items())[:5])
    )
    
    nba_body = (
        _cards(
            _card("Win/Loss Accuracy",  f"{nba_metrics['accuracy']}%",  "#2e86c1"),
            _card("Score MAE",          f"±{nba_metrics['score_mae']} pts", "#2e86c1"),
            _card("Pt Diff MAE",        f"±{nba_metrics['diff_mae']} pts",  "#2e86c1"),
            _card("Score R²",           str(nba_metrics["score_r2"]),       "#2e86c1"),
            _card("Training Rows",      f"{nba_metrics['n_train']:,}",      "#2e86c1"),
            _card("Test Rows",          f"{nba_metrics['n_test']:,}",       "#2e86c1"),
        )
        + "<h4 style='color:#2c3e50;margin-top:20px'>Top 5 Predictive Features</h4>"
        + f"<table class='fi-table'><thead><tr><th>Feature</th><th>Importance</th></tr></thead>"
        + f"<tbody>{fi_rows}</tbody></table>"
        + _img(cmap.get("nba_feature_importance.png", ""), "Feature importances")
    )

    # LOOCV Section
    pt_rows = "".join(
        f"<tr>"
        f"<td style='color:{'#1a5276' if t=='Men' else '#922b21'};font-weight:600'>{t}</td>"
        f"<td class='tc'>{m['n']}</td>"
        f"<td class='tc'>{m['accuracy']}%</td>"
        f"<td class='tc'>±{m['score_mae']} pts</td>"
        f"</tr>"
        for t, m in loocv["per_team"].items()
    )
    
    loocv_body = (
        _cards(
            _card("Games Evaluated",  str(loocv["n_games"]),     "#16a085"),
            _card("Win/Loss Accuracy",f"{loocv['accuracy']}%",   "#16a085"),
            _card("Score MAE",        f"±{loocv['score_mae']} pts","#16a085"),
            _card("Pt Diff MAE",      f"±{loocv['diff_mae']} pts", "#16a085"),
        )
        + "<h4 style='color:#2c3e50;margin-top:20px'>Per-Team Results</h4>"
        + f"<table class='fi-table'><thead><tr>"
        + f"<th>Team</th><th>Games</th><th>Accuracy</th><th>Score MAE</th>"
        + f"</tr></thead><tbody>{pt_rows}</tbody></table>"
        + "<h4 style='color:#2c3e50;margin-top:20px'>Game-by-Game Detail</h4>"
        + _loocv_table(loocv["details"])
        + _img(cmap.get("loocv_scatter.png", ""), "LOOCV scatter")
    )

    # Prediction Section
    pred_body = (
        f'<div class="preds-wrap">'
        + _pred_box(men_pred, "#1a5276")
        + _pred_box(women_pred, "#922b21")
        + "</div>"
        + "<p class='note' style='margin-top:14px'>Predictions use the NBA-trained "
        + "Gradient Boosting model with isotonic probability calibration, corrected for "
        + "IE University's scoring range via training-set bias estimation.</p>"
    )

    # Full HTML Assembly
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width,initial-scale=1.0">
    <title>IE University Basketball — Analytics &amp; Prediction Report</title>
    <style>{CSS}</style>
</head>
<body>
<div class="container">

<h1>🏀 IE University Basketball<br>Analytics &amp; Prediction System</h1>
<p class="subtitle">
    Generated: {now} &nbsp;|&nbsp;
    NBA 2024-25 Season (1,320 games · 30 teams) &nbsp;|&nbsp;
    IE University 2025-26 (26 games · 2 teams)
</p>

{_section("Performance Analytics — All 15 Metrics", analytics_body, "📊")}

{_section("Score Timeline &amp; Win Rate Trend",
    _img(cmap.get("ie_score_timeline.png",""), "Score Timeline") +
    _img(cmap.get("ie_rolling_win_rate.png",""), "Rolling Win Rate"), "📈")}

{_section("Men vs Women — All 15 Metrics Side by Side",
    _metrics_table_15(comparison["rows"])
    + f"<p class='metric-note' style='margin-top:16px'><em>{comparison['summary']}</em></p>"
    + _img(cmap.get("ie_men_vs_women.png",""), "Men vs Women")
    + _img(cmap.get("ie_home_away_heatmap.png",""), "Home Away"), "⚡")}

{_section("NBA Prediction Engine — Training Results", nba_body, "🤖")}

{_section("Model Evaluation on IE Data — Leave-One-Out Cross-Validation",
    loocv_body, "🔬")}

{_section("Next Game Predictions", pred_body, "🎯")}

<p style="text-align:center;font-size:11px;color:#aaa;margin-top:28px">
    IE University Basketball Analytics System &nbsp;|&nbsp;
    NBA 2024-25 Training Data &nbsp;|&nbsp;
    scikit-learn: Random Forest + Gradient Boosting + Isotonic Calibration
</p>

</div>
</body>
</html>"""

    out = os.path.join(OUTPUT_DIR, "basketball_analytics_report.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
        
    print(f"\n[Report] Saved -> {out}")
    return out