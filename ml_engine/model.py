import os
import pickle
from typing import Dict, Any
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, 
    classification_report,
    mean_absolute_error, 
    r2_score
)

from data_pipeline.config import RANDOM_STATE, TEST_SIZE, CALIB_FOLDS, MODEL_PATH
from data_pipeline.features import build, X_y, FEATURES

"""
Machine Learning Prediction Engine
Defines four scikit-learn pipelines trained on the NBA 2024-25 season data.

Pipelines (SimpleImputer -> StandardScaler -> Estimator):
- clf_win   : RandomForestClassifier    (Win / Loss label)
- clf_prob  : GradientBoosting+Isotonic (Win probability %)
- reg_diff  : GradientBoostingRegressor (Expected point differential)
- reg_score : GradientBoostingRegressor (Expected team score)
"""

def _pipe(estimator: Any) -> Pipeline:
    """Helper to wrap an estimator with standard imputation and scaling."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   estimator),
    ])


class PredictionEngine:
    """
    Core ML Engine.
    Trains on dataset, persists to disk, and exposes a clean predict() interface.
    """

    def __init__(self):
        self.clf_win = None
        self.clf_prob = None
        self.reg_diff = None
        self.reg_score = None
        self.metrics: Dict[str, Any] = {}
        self.trained: bool = False

    # ------------------- Training Core -------------------

    def train(self, nba_df: pd.DataFrame, verbose: bool = True) -> Dict[str, Any]:
        """
        Full training routine.
        Splits data, trains all pipelines, evaluates metrics, and saves to disk.
        """
        if verbose:
            print("\n[Model] Building features...")

        feat = build(nba_df)
        X, yw, ys, yd, _ = X_y(feat, filter_history=True)

        X_tr, X_te, yw_tr, yw_te, ys_tr, ys_te, yd_tr, yd_te = train_test_split(
            X, yw, ys, yd,
            test_size=TEST_SIZE, 
            random_state=RANDOM_STATE, 
            stratify=yw
        )

        if verbose:
            print(f"[Model] Train rows : {len(X_tr):,} | Test rows : {len(X_te):,}")

        # Define pipelines structure
        specs = [
            (
                "clf_win",
                _pipe(RandomForestClassifier(
                    n_estimators=300, max_depth=8, min_samples_leaf=10,
                    random_state=RANDOM_STATE, n_jobs=-1
                )),
                yw_tr, "classifier"
            ),
            (
                "clf_prob",
                _pipe(CalibratedClassifierCV(
                    GradientBoostingClassifier(
                        n_estimators=200, learning_rate=0.05,
                        max_depth=4, subsample=0.8,
                        random_state=RANDOM_STATE
                    ),
                    cv=CALIB_FOLDS, method="isotonic"
                )),
                yw_tr, "classifier"
            ),
            (
                "reg_diff",
                _pipe(GradientBoostingRegressor(
                    n_estimators=200, learning_rate=0.05,
                    max_depth=4, subsample=0.8,
                    random_state=RANDOM_STATE
                )),
                yd_tr, "regressor"
            ),
            (
                "reg_score",
                _pipe(GradientBoostingRegressor(
                    n_estimators=200, learning_rate=0.05,
                    max_depth=4, subsample=0.8,
                    random_state=RANDOM_STATE
                )),
                ys_tr, "regressor"
            ),
        ]

        # Fit all pipelines
        for attr, pipe, y_tr, kind in specs:
            if verbose:
                print(f"[Model] Training {attr}...")
            pipe.fit(X_tr, y_tr)
            setattr(self, attr, pipe)

        # Evaluate models
        yw_pred = self.clf_win.predict(X_te)
        yd_pred = self.reg_diff.predict(X_te)
        ys_pred = self.reg_score.predict(X_te)

        # Feature importances extraction (from Random Forest)
        rf_model = self.clf_win.named_steps["model"]
        feature_importances = dict(sorted(
            zip(FEATURES, rf_model.feature_importances_),
            key=lambda x: x[1], reverse=True
        ))

        self.metrics = {
            "accuracy"    : round(accuracy_score(yw_te, yw_pred) * 100, 2),
            "diff_mae"    : round(mean_absolute_error(yd_te, yd_pred), 2),
            "score_mae"   : round(mean_absolute_error(ys_te, ys_pred), 2),
            "diff_r2"     : round(r2_score(yd_te, yd_pred), 4),
            "score_r2"    : round(r2_score(ys_te, ys_pred), 4),
            "clf_report"  : classification_report(yw_te, yw_pred, target_names=["Loss", "Win"]),
            "n_train"     : len(X_tr),
            "n_test"      : len(X_te),
            "feature_imp" : feature_importances,
        }
        self.trained = True

        if verbose:
            self._print_training_results()

        self.save()
        return self.metrics

    def _print_training_results(self) -> None:
        """Displays formatted evaluation metrics."""
        m = self.metrics
        w = 60
        print(f"\n{'='*w}")
        print("NBA MODEL - TRAINING RESULTS")
        print(f"{'='*w}")
        print(f"Train rows        : {m['n_train']:,}")
        print(f"Test rows         : {m['n_test']:,}")
        print(f"\nWin/Loss Accuracy : {m['accuracy']}%")
        print(f"Pt Diff MAE       : ±{m['diff_mae']} pts")
        print(f"Score MAE         : ±{m['score_mae']} pts")
        print(f"Pt Diff R²        : {m['diff_r2']}")
        print(f"\n{m['clf_report']}")
        print("Feature Importances (Top 5):")
        
        for i, (feat_name, val) in enumerate(list(m["feature_imp"].items())[:5], 1):
            bar = "█" * int(val * 100)
            print(f"  {i}. {feat_name:<18} {val:.4f}  {bar}")
        print(f"{'='*w}")

    # ------------------- Persistence -------------------

    def save(self) -> None:
        """Serializes the trained models to disk."""
        with open(MODEL_PATH, "wb") as fh:
            pickle.dump({
                k: getattr(self, k) for k in (
                    "clf_win", "clf_prob", "reg_diff", "reg_score", "metrics"
                )
            }, fh)
        print(f"\n[Model] Saved -> {MODEL_PATH}")

    def load(self) -> None:
        """Loads serialized models from disk."""
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"No model at {MODEL_PATH}. Run .train() first.")
        
        with open(MODEL_PATH, "rb") as fh:
            d = pickle.load(fh)
            
        for k, v in d.items():
            setattr(self, k, v)
            
        self.trained = True
        print("[Model] Loaded from disk.")

    # ------------------- Inference -------------------

    def predict(self, team_stats: Dict[str, float], opp_stats: Dict[str, float], is_home: int = 1, rest_days: int = 3) -> Dict[str, Any]:
        """
        Predicts the outcome of an upcoming game based on current rolling stats.
        """
        if not self.trained:
            raise RuntimeError("Call .train() or .load() first.")

        row = pd.DataFrame([{
            "team_pts_L5"  : team_stats.get("pts_L5", 0),
            "team_pts_L10" : team_stats.get("pts_L10", 0),
            "opp_pts_L5"   : team_stats.get("conceded_L5", 0),
            "opp_pts_L10"  : team_stats.get("conceded_L10", 0),
            "win_rate_L5"  : team_stats.get("win_rate_L5", 0.5),
            "win_rate_L10" : team_stats.get("win_rate_L10", 0.5),
            "pt_diff_L5"   : team_stats.get("diff_L5", 0),
            "opp_strength" : opp_stats.get("pts_L5", 0),
            "is_home"      : is_home,
            "rest_days"    : rest_days,
        }])

        win  = int(self.clf_win.predict(row)[0])
        prob = float(self.clf_prob.predict_proba(row)[0, 1]) * 100
        diff = float(self.reg_diff.predict(row)[0])
        sc   = float(self.reg_score.predict(row)[0])

        return {
            "predicted_result" : "Win" if win == 1 else "Loss",
            "win_probability"  : round(prob, 1),
            "exp_score"        : round(sc, 1),
            "exp_opp_score"    : round(sc - diff, 1),
            "exp_diff"         : round(diff, 1),
        }


if __name__ == "__main__":
    from data_loader import load_nba
    engine = PredictionEngine()
    engine.train(load_nba())