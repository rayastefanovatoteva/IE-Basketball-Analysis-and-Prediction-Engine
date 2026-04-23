"""
Domain Adaptation Module (University Predictor)
Adapts the NBA-trained PredictionEngine to IE University basketball.

The challenge: IE has only 13 games per team, far too few to train a
separate model. Strategy:

  1. Transfer learning — apply the NBA-trained pipelines directly.
     Rolling-average features are league-agnostic.
  2. Bias correction — NBA scoring (~110 pts/game) differs from IE (~60 pts/game). 
     We measure the systematic over-prediction on the IE training split and subtract it.
  3. Leave-One-Out Cross-Validation (LOOCV) — the only statistically
     sound evaluation method for a 13-game sample.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.metrics import accuracy_score, mean_absolute_error

from data_pipeline.features import build, X_y, FEATURES
from ml_engine.model import PredictionEngine

class UniversityPredictor:
    """
    Wraps a trained PredictionEngine and handles IE-specific adaptation.

    Usage:
        up = UniversityPredictor(engine)
        up.fit(ie_df)
        pred = up.predict_next_game("Men", "Opponent", is_home=1, ie_df=ie_df)
        loocv = up.loocv(ie_df)
    """

    def __init__(self, engine: PredictionEngine) -> None:
        if not engine.trained:
            raise ValueError("Provide a trained PredictionEngine.")
        
        self.engine = engine
        self._feat = None           # cached feature-enriched IE DataFrame
        self.bias: Dict[str, float] = {"score": 0.0, "diff": 0.0}
        self._fit = False

    # ------------------- Bias Correction ------------------- 

    def fit(self, ie_df: pd.DataFrame) -> Dict[str, float]:
        """
        Compute systematic prediction bias using all IE games that have
        sufficient rolling-feature history, then cache the enriched frame.
        """
        feat = build(ie_df)
        self._feat = feat

        X, _, ys, yd, _ = X_y(feat, filter_history=True)
        
        if X.empty:
            print("[University] Insufficient history — using raw model outputs.")
            self._fit = True
            return self.bias

        ps = self.engine.reg_score.predict(X)
        pd_ = self.engine.reg_diff.predict(X)

        self.bias["score"] = float(np.mean(ps - ys.values))
        self.bias["diff"]  = float(np.mean(pd_ - yd.values))
        self._fit = True

        print(
            f"[University] Bias correction — "
            f"score {self.bias['score']:+.1f} pts | "
            f"diff {self.bias['diff']:+.1f} pts"
        )
        return self.bias


    # ------------------- Per-Game Prediction ------------------- 

    def predict_next_game(
        self,
        team: str,
        opponent: str,
        is_home: int,
        ie_df: pd.DataFrame = None,
        rest_days: int = 7
    ) -> Dict[str, Any]:
        """
        Predict the next game for an IE team using its most recent
        rolling statistics as the feature input.
        """
        if not self._fit:
            raise RuntimeError("Call .fit(ie_df) first.")

        feat = build(ie_df) if ie_df is not None else self._feat
        last = (
            feat[feat["team"] == team]
            .sort_values("date")
            .iloc[-1]
        )

        team_stats = {
            "pts_L5":       last["team_pts_L5"],
            "pts_L10":      last["team_pts_L10"],
            "conceded_L5":  last["opp_pts_L5"],
            "conceded_L10": last["opp_pts_L10"],
            "win_rate_L5":  last["win_rate_L5"],
            "win_rate_L10": last["win_rate_L10"],
            "diff_L5":      last["pt_diff_L5"],
        }
        opp_stats = {"pts_L5": feat["opp_strength"].median()}

        raw = self.engine.predict(team_stats, opp_stats, is_home, rest_days)

        c_score = raw["exp_score"] - self.bias["score"]
        c_diff  = raw["exp_diff"]  - self.bias["diff"]

        return {
            "team":             team,
            "opponent":         opponent,
            "venue":            "Home" if is_home else "Away",
            "predicted_result": "Win" if c_diff > 0 else "Loss",
            "win_probability":  raw["win_probability"],
            "exp_score":        round(c_score, 1),
            "exp_opp_score":    round(c_score - c_diff, 1),
            "exp_diff":         round(c_diff, 1),
            "bias_score":       round(self.bias["score"], 1),
            "bias_diff":        round(self.bias["diff"], 1),
        }


    def print_prediction(self, p: Dict[str, Any]) -> None:
        """Formats and prints the prediction dictionary cleanly to the console."""
        w = 60
        sign = "+" if p["exp_diff"] >= 0 else ""
        icon = "[WIN]" if p["predicted_result"] == "Win" else "[LOSS]"
        
        print(f"\n{'='*w}")
        print(f"NEXT GAME PREDICTION | IE {p['team'].upper()}")
        print(f"{'='*w}")
        print(f"  Opponent         :  {p['opponent']}")
        print(f"  Venue            :  {p['venue']}")
        print(f"{'-'*w}")
        print(f"  Predicted Result :  {icon}")
        print(f"  Win Probability  :  {p['win_probability']}%")
        print(f"  Expected Score   :  IE {p['exp_score']} — Opp {p['exp_opp_score']}")
        print(f"  Expected Margin  :  {sign}{p['exp_diff']} pts")
        print(f"{'-'*w}")
        print(
            f"  Bias correction  :  score {p['bias_score']:+.1f} pts | "
            f"diff {p['bias_diff']:+.1f} pts"
        )
        print(f"{'='*w}\n")

    # ------------------- LOOCV Evaluation -------------------

    def loocv(self, ie_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Leave-One-Out Cross-Validation on IE data.
        For each game with enough prior history, estimates bias on all other 
        games and predicts the held-out game.
        """
        print("\n[University] Running LOOCV...")

        feat = build(ie_df)
        eligible = feat[feat["has_history"]].index.tolist()

        actual_w, pred_w = [], []
        actual_d, pred_d = [], []
        actual_s, pred_s = [], []
        details = []

        for idx in eligible:
            test = feat.loc[idx]
            others = feat.drop(index=idx)

            X_tr, _, ys_tr, _, _ = X_y(others, filter_history=False)
            X_te = feat.loc[[idx], FEATURES].copy()
            
            # Modern Pandas Syntax (Avoiding inplace=True)
            X_te = X_te.replace([np.inf, -np.inf], np.nan)
            for col in X_te.columns:
                med = X_tr[col].median() if col in X_tr else 0.0
                X_te[col] = X_te[col].fillna(0.0 if np.isnan(med) else med)

            # Per-fold bias calculation
            ps_tr = self.engine.reg_score.predict(X_tr)
            b_score = float(np.mean(ps_tr - ys_tr.values))

            raw_sc = float(self.engine.reg_score.predict(X_te)[0])
            raw_df = float(self.engine.reg_diff.predict(X_te)[0])

            c_sc = raw_sc - b_score
            c_df = raw_df - b_score
            c_win = 1 if c_df > 0 else 0

            actual_w.append(int(test["win"]))
            pred_w.append(c_win)
            actual_d.append(float(test["point_diff"]))
            pred_d.append(c_df)
            actual_s.append(float(test["team_score"]))
            pred_s.append(c_sc)

            details.append({
                "team":          test["team"],
                "date":          test["date"].strftime("%d %b %Y"),
                "opponent":      test["opponent"],
                "actual_result": "Win" if test["win"] == 1 else "Loss",
                "pred_result":   "Win" if c_win == 1 else "Loss",
                "correct":       "✓" if int(test["win"]) == c_win else "✗",
                "actual_score":  int(test["team_score"]),
                "pred_score":    round(c_sc, 1),
                "actual_diff":   int(test["point_diff"]),
                "pred_diff":     round(c_df, 1),
            })

        acc = accuracy_score(actual_w, pred_w) * 100
        mae_s = mean_absolute_error(actual_s, pred_s)
        mae_d = mean_absolute_error(actual_d, pred_d)

        det_df = pd.DataFrame(details)
        per_team = {}
        for team, grp in det_df.groupby("team"):
            per_team[team] = {
                "n":         len(grp),
                "accuracy":  round((grp["correct"] == "✓").sum() / len(grp) * 100, 1),
                "score_mae": round(mean_absolute_error(grp["actual_score"], grp["pred_score"]), 1),
            }

        results = {
            "n_games":   len(eligible),
            "accuracy":  round(acc, 1),
            "score_mae": round(mae_s, 1),
            "diff_mae":  round(mae_d, 1),
            "per_team":  per_team,
            "details":   details,
        }
        
        self._print_loocv(results)
        return results


    def _print_loocv(self, r: Dict[str, Any]) -> None:
        """Formats and prints the LOOCV summary to the console."""
        w = 72
        print(f"\n{'='*w}")
        print("IE UNIVERSITY — Leave-One-Out Cross-Validation")
        print(f"{'='*w}")
        print(f"  Games evaluated   :  {r['n_games']}")
        print(f"  Win/Loss Accuracy :  {r['accuracy']}%")
        print(f"  Score MAE         :  ±{r['score_mae']} pts")
        print(f"  Pt Diff MAE       :  ±{r['diff_mae']} pts\n")
        
        for team, m in r["per_team"].items():
            print(
                f"  {team:<7} ->  {m['n']} games | "
                f"Accuracy {m['accuracy']}% | Score MAE ±{m['score_mae']} pts"
            )
            
        print(f"\n  {'Date':<14} {'Team':<9} {'Opponent':<28} {'Actual':>7} {'Pred':>7}  OK")
        print(f"  {'-'*68}")
        
        for d in r["details"]:
            opp = d["opponent"][:25]
            print(
                f"  {d['date']:<14} {d['team']:<9} {opp:<28} "
                f"{d['actual_result']:>7} {d['pred_result']:>7}  {d['correct']}"
            )
        print(f"{'='*w}")


if __name__ == "__main__":
    from data_loader import load_nba, load_ie
    from model import PredictionEngine

    engine = PredictionEngine()
    engine.train(load_nba(), verbose=False)

    up = UniversityPredictor(engine)
    ie_df = load_ie()
    up.fit(ie_df)

    for team in ["Men", "Women"]:
        p = up.predict_next_game(team, "Next Opponent", is_home=1, ie_df=ie_df)
        up.print_prediction(p)

    up.loocv(ie_df)