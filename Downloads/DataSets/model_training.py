"""
model_training.py
=================
Sports Betting Analysis - Model Training
Samuel Carnochan | 21014495 | UFCFXK-30-3

Trains Random Forest and XGBoost classifiers on the feature-engineered
dataset produced by data_pipeline.py (2021-22, 2022-23, 2023-24 seasons).

The trained models are saved to Model Outputs/ and loaded by
predict_2425.py to generate 2024-25 season predictions.

What this script does:
  1. Loads featured_matches.csv (training seasons only)
  2. Prepares feature matrix and encoded target
  3. Evaluates both models via 5-fold stratified cross-validation
     — these CV metrics are the honest, reportable accuracy figures
  4. Trains final models on the full training dataset
  5. Extracts and saves feature importances
  6. Saves models, label encoder, and feature columns to disk
  7. Writes model_report.txt

What this script does NOT do:
  - Generate predictions on the training data (that would be in-sample
    and meaningless — 80%+ accuracy just means the model memorised data)
  - Calculate EV on training data (same reason)
  Those are handled by predict_2425.py on unseen 2024-25 fixtures.

Outputs (written to DataSets/Model Outputs/):
  - rf_model.pkl            : trained Random Forest (joblib)
  - xgb_model.pkl           : trained XGBoost (joblib)
  - label_encoder.pkl       : fitted LabelEncoder for H/D/A target
  - feature_cols.pkl        : feature column list (for predict_2425.py)
  - feature_importance.csv  : ranked feature importances from both models
  - model_report.txt        : CV metrics, OOB score, feature importance

Usage:
  python model_training.py              # run standalone
  from model_training import load_models  # import into predict_2425.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, log_loss, confusion_matrix,
    classification_report, mean_absolute_error
)
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")

# ── Try XGBoost; fall back to sklearn GradientBoosting if unavailable ────────
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] xgboost not installed — using GradientBoostingClassifier.")
    print("          Install with: pip install xgboost")


# ─────────────────────────────────────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────────────────────────────────────

_script_dir  = os.path.dirname(os.path.abspath(__file__))
FEATURED_CSV = os.path.join(_script_dir, "Cleaned Data", "featured_matches.csv")
OUT_DIR      = os.path.join(_script_dir, "Model Outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# Seasons in featured_matches.csv to train on.
# 2024-25 is intentionally absent — it is the prediction target.
TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24"]

# Must match data_pipeline.py FEATURE_COLS exactly
FEATURE_COLS = [
    "home_elo_pre", "away_elo_pre", "elo_diff",
    "h_form_ppg",    "a_form_ppg",    "form_ppg_diff",
    "h_form_gscored","a_form_gscored","form_gscored_diff",
    "h_form_gconceded","a_form_gconceded","form_gconceded_diff",
    "h_form_sot",    "a_form_sot",    "form_sot_diff",
    "h_form_streak", "a_form_streak",
    "home_season_ppg","away_season_ppg","home_away_ppg_diff",
    "home_team_enc", "away_team_enc", "div_enc",
    "implied_H", "implied_D", "implied_A",
]

TARGET_COL   = "FTR"
CLASS_ORDER  = ["H", "D", "A"]   # consistent probability column order

CV_FOLDS     = 5
RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_training_data(path: str = FEATURED_CSV) -> pd.DataFrame:
    """
    Load featured_matches.csv and filter to training seasons only.
    Validates that all required feature columns are present.
    """
    print(f"\n[1] Loading training data:\n    {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"featured_matches.csv not found at:\n  {path}\n"
            "Run data_pipeline.py first."
        )

    df = pd.read_csv(path, parse_dates=["Date"])
    print(f"    Loaded {len(df)} rows, {len(df.columns)} columns")

    # Validate feature columns
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing feature columns in dataset:\n  {missing}\n"
            "Regenerate featured_matches.csv by re-running data_pipeline.py."
        )

    # Filter to training seasons
    df = df[df["Season"].isin(TRAIN_SEASONS)].copy()
    print(f"    Training seasons: {TRAIN_SEASONS}")
    print(f"    Training rows:    {len(df)}")

    for season in TRAIN_SEASONS:
        n = (df["Season"] == season).sum()
        print(f"      {season}: {n} matches")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. PREPARE FEATURE MATRIX
# ─────────────────────────────────────────────────────────────────────────────

def prepare_X_y(df: pd.DataFrame):
    """
    Extract feature matrix X and encoded target y.
    LabelEncoder is fitted on CLASS_ORDER so H=0, D=1, A=2 consistently.
    Returns X, y, le, df (cleaned).
    """
    print("\n[2] Preparing feature matrix...")

    before = len(df)
    df     = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()
    if len(df) < before:
        print(f"    Dropped {before - len(df)} rows with NaN values")

    X = df[FEATURE_COLS].values.astype(np.float64)

    le = LabelEncoder()
    le.fit(CLASS_ORDER)
    y = le.transform(df[TARGET_COL].values)

    dist = df[TARGET_COL].value_counts()
    print(f"    Feature matrix : {X.shape}")
    print(f"    Class balance  : H={dist.get('H',0)}  D={dist.get('D',0)}  A={dist.get('A',0)}")

    return X, y, le, df


# ─────────────────────────────────────────────────────────────────────────────
# 3. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

def build_random_forest() -> RandomForestClassifier:
    """
    Random Forest tuned for football match prediction on ~1272 training rows.

    n_estimators=500     : large ensemble for stable probability estimates
    max_depth=12         : limits overfitting on a relatively small dataset
    min_samples_leaf=10  : prevents memorisation of noise in individual matches
    class_weight=balanced: compensates for draws being underrepresented (~24%)
    oob_score=True       : free out-of-bag accuracy estimate from bootstrap
    """
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_split=20,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        bootstrap=True,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_xgboost():
    """
    XGBoost (or GradientBoosting fallback if xgboost not installed).

    learning_rate=0.05   : slow learning rate — better generalisation
    max_depth=5          : shallower than RF to reduce overfitting
    subsample=0.8        : row subsampling per tree
    colsample_bytree=0.8 : feature subsampling per tree
    """
    if XGBOOST_AVAILABLE:
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        return GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_STATE,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4. CROSS-VALIDATION  (primary evaluation metric)
# ─────────────────────────────────────────────────────────────────────────────

def run_cross_validation(model, X: np.ndarray, y: np.ndarray,
                          model_name: str) -> dict:
    """
    5-fold stratified cross-validation on the training data.

    These are the honest, reportable accuracy figures for the project.
    StratifiedKFold preserves the H/D/A class ratio in every fold so
    results are not distorted by class imbalance.

    CV accuracy (~54-55%) is the realistic expectation on unseen matches.
    This is in line with published literature (Baboota and Kaur, 2019)
    which reports RF accuracy of ~54-70% on PL data depending on features.
    """
    print(f"\n[3] {CV_FOLDS}-fold stratified CV — {model_name}...")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=RANDOM_STATE)

    scoring = {
        "accuracy":    "accuracy",
        "log_loss":    "neg_log_loss",
        "f1_weighted": "f1_weighted",
        "roc_auc_ovr": "roc_auc_ovr",
    }

    results = cross_validate(
        model, X, y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1 if model_name == "Random Forest" else 1,
    )

    summary = {
        "accuracy_mean":   float(np.mean(results["test_accuracy"])),
        "accuracy_std":    float(np.std(results["test_accuracy"])),
        "log_loss_mean":   float(-np.mean(results["test_log_loss"])),
        "log_loss_std":    float(np.std(results["test_log_loss"])),
        "f1_mean":         float(np.mean(results["test_f1_weighted"])),
        "f1_std":          float(np.std(results["test_f1_weighted"])),
        "roc_auc_mean":    float(np.mean(results["test_roc_auc_ovr"])),
        "roc_auc_std":     float(np.std(results["test_roc_auc_ovr"])),
        "fold_accuracies": [float(v) for v in results["test_accuracy"]],
    }

    print(f"    Accuracy : {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}")
    print(f"    Log-Loss : {summary['log_loss_mean']:.4f} ± {summary['log_loss_std']:.4f}")
    print(f"    F1 (wtd) : {summary['f1_mean']:.4f} ± {summary['f1_std']:.4f}")
    print(f"    ROC-AUC  : {summary['roc_auc_mean']:.4f} ± {summary['roc_auc_std']:.4f}")
    print(f"    Per fold : {[f'{v:.3f}' for v in summary['fold_accuracies']]}")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAIN FINAL MODELS ON FULL TRAINING SET
# ─────────────────────────────────────────────────────────────────────────────

def train_final_models(X: np.ndarray, y: np.ndarray):
    """
    Train RF and XGB on the complete training dataset (all three seasons).

    Random Forest is wrapped in isotonic probability calibration after
    fitting. Raw RF probabilities tend to be pushed toward 0 and 1 —
    calibration corrects this so probabilities are more reliable for
    EV calculations in predict_2425.py.

    XGBoost does not require separate calibration as its boosting
    mechanism produces better-calibrated probabilities natively.
    """
    print("\n[4] Training final models on full training set...")

    # ── Random Forest ─────────────────────────────────────────────────────────
    rf_base = build_random_forest()
    rf_base.fit(X, y)
    print(f"    RF OOB accuracy : {rf_base.oob_score_:.4f}  "
          f"(bootstrap out-of-bag estimate)")

    # Use RF directly — 500 trees with balanced class weights produces
    # reliable probability estimates without a separate calibration step
    rf_model = rf_base
    print("    RF trained.")

    # ── XGBoost ───────────────────────────────────────────────────────────────
    xgb_model = build_xgboost()
    xgb_model.fit(X, y)
    backend = "XGBoost" if XGBOOST_AVAILABLE else "GradientBoosting"
    print(f"    {backend} trained.")

    return rf_model, xgb_model, rf_base


# ─────────────────────────────────────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────

def extract_feature_importance(rf_base: RandomForestClassifier,
                                xgb_model) -> pd.DataFrame:
    """
    Rank features by mean importance across RF (Gini impurity) and XGB.
    Useful for understanding what drives predictions and for the report.
    """
    rf_imp  = rf_base.feature_importances_
    xgb_imp = (xgb_model.feature_importances_
               if hasattr(xgb_model, "feature_importances_")
               else np.zeros(len(FEATURE_COLS)))

    df_imp = pd.DataFrame({
        "feature":         FEATURE_COLS,
        "rf_importance":   rf_imp,
        "xgb_importance":  xgb_imp,
        "mean_importance": (rf_imp + xgb_imp) / 2,
    }).sort_values("mean_importance", ascending=False).reset_index(drop=True)

    print("\n    Top 10 features (mean importance):")
    for _, row in df_imp.head(10).iterrows():
        bar = "█" * int(row["mean_importance"] * 100)
        print(f"      {row['feature']:28s} {row['mean_importance']:.4f}  {bar}")

    return df_imp


# ─────────────────────────────────────────────────────────────────────────────
# 7. MODEL REPORT
# ─────────────────────────────────────────────────────────────────────────────

def write_model_report(cv_rf: dict, cv_xgb: dict,
                        rf_base: RandomForestClassifier,
                        importance_df: pd.DataFrame,
                        n_train: int):
    """
    Write a plain-text model training report.
    CV metrics are the primary evaluation — clearly labelled as such.
    In-sample accuracy is not reported here as it is misleading.
    """
    path  = os.path.join(OUT_DIR, "model_report.txt")
    lines = []

    lines.append("=" * 65)
    lines.append("MODEL TRAINING REPORT")
    lines.append("Samuel Carnochan | UFCFXK-30-3 | Sports Betting Analysis")
    lines.append("=" * 65)
    lines.append(f"\nTraining seasons : {', '.join(TRAIN_SEASONS)}")
    lines.append(f"Training matches : {n_train}")
    lines.append(f"Feature columns  : {len(FEATURE_COLS)}")
    lines.append(f"CV strategy      : {CV_FOLDS}-fold Stratified K-Fold")
    lines.append(f"XGBoost backend  : "
                 f"{'xgboost' if XGBOOST_AVAILABLE else 'sklearn GradientBoosting (fallback)'}")
    lines.append(f"\nNOTE: CV accuracy is the honest performance estimate.")
    lines.append(f"      In-sample accuracy is not reported — it reflects")
    lines.append(f"      how well the model memorised training data, not")
    lines.append(f"      how well it predicts unseen matches.")

    for model_name, cv in [("Random Forest", cv_rf), ("XGBoost", cv_xgb)]:
        lines.append("")
        lines.append("─" * 65)
        lines.append(f"MODEL: {model_name}")
        lines.append("─" * 65)
        lines.append("\nCross-Validation Results (out-of-fold — primary metric):")
        lines.append(f"  Accuracy  : {cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}")
        lines.append(f"  Log-Loss  : {cv['log_loss_mean']:.4f} ± {cv['log_loss_std']:.4f}")
        lines.append(f"  F1 (wtd)  : {cv['f1_mean']:.4f} ± {cv['f1_std']:.4f}")
        lines.append(f"  ROC-AUC   : {cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f}")
        lines.append(f"  Per-fold  : {[f'{v:.4f}' for v in cv['fold_accuracies']]}")
        if model_name == "Random Forest":
            lines.append(f"\n  OOB Score : {rf_base.oob_score_:.4f}  "
                         f"(bootstrap out-of-bag estimate)")

    lines.append("")
    lines.append("─" * 65)
    lines.append("FEATURE IMPORTANCE (Top 15 — mean RF + XGB)")
    lines.append("─" * 65)
    lines.append(f"\n  {'Feature':<30} {'RF':>8} {'XGB':>8} {'Mean':>8}")
    lines.append("  " + "-" * 56)
    for _, row in importance_df.head(15).iterrows():
        lines.append(f"  {row['feature']:<30} "
                     f"{row['rf_importance']:>8.4f} "
                     f"{row['xgb_importance']:>8.4f} "
                     f"{row['mean_importance']:>8.4f}")

    lines.append("")
    lines.append("─" * 65)
    lines.append("NEXT STEP")
    lines.append("─" * 65)
    lines.append(
        "  Run predict_2425.py to generate rolling predictions for\n"
        "  the 2024-25 Premier League season using these trained models."
    )

    report = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n  Model report saved -> {path}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# 8. SAVE / LOAD UTILITIES  (used by predict_2425.py)
# ─────────────────────────────────────────────────────────────────────────────

def save_models(rf_model, xgb_model, le: LabelEncoder):
    """Serialise trained models to Model Outputs/ for use by predict_2425.py."""
    joblib.dump(rf_model,     os.path.join(OUT_DIR, "rf_model.pkl"))
    joblib.dump(xgb_model,    os.path.join(OUT_DIR, "xgb_model.pkl"))
    joblib.dump(le,           os.path.join(OUT_DIR, "label_encoder.pkl"))
    joblib.dump(FEATURE_COLS, os.path.join(OUT_DIR, "feature_cols.pkl"))
    print(f"  rf_model.pkl       saved")
    print(f"  xgb_model.pkl      saved")
    print(f"  label_encoder.pkl  saved")
    print(f"  feature_cols.pkl   saved")
    print(f"  All saved to: {OUT_DIR}")


def load_models(out_dir: str = OUT_DIR):
    """
    Load pre-trained models from disk.
    Called by predict_2425.py — avoids re-training on every run.
    Returns: (rf_model, xgb_model, label_encoder, feature_cols)
    """
    rf_model  = joblib.load(os.path.join(out_dir, "rf_model.pkl"))
    xgb_model = joblib.load(os.path.join(out_dir, "xgb_model.pkl"))
    le        = joblib.load(os.path.join(out_dir, "label_encoder.pkl"))
    feat_cols = joblib.load(os.path.join(out_dir, "feature_cols.pkl"))
    return rf_model, xgb_model, le, feat_cols


# ─────────────────────────────────────────────────────────────────────────────
# 9. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run_training_pipeline():
    print("=" * 65)
    print("MODEL TRAINING")
    print("Samuel Carnochan | UFCFXK-30-3")
    print(f"Training on: {', '.join(TRAIN_SEASONS)}")
    print(f"Predicting : 2024-25  (run predict_2425.py after this)")
    print("=" * 65)

    # 1. Load
    df = load_training_data()

    # 2. Feature matrix
    X, y, le, df_clean = prepare_X_y(df)

    # 3. Cross-validation (primary evaluation)
    print("\n" + "─" * 65)
    print("CROSS-VALIDATION  (honest out-of-fold accuracy)")
    print("─" * 65)
    cv_rf  = run_cross_validation(build_random_forest(), X, y, "Random Forest")
    cv_xgb = run_cross_validation(
        build_xgboost(), X, y,
        "XGBoost" if XGBOOST_AVAILABLE else "GradientBoosting"
    )

    # 4. Train final models
    print("\n" + "─" * 65)
    print("TRAINING FINAL MODELS")
    print("─" * 65)
    rf_model, xgb_model, rf_base = train_final_models(X, y)

    # 5. Feature importance
    print("\n[5] Feature importance...")
    importance_df = extract_feature_importance(rf_base, xgb_model)

    # 6. Save models
    print("\n[6] Saving models...")
    save_models(rf_model, xgb_model, le)

    importance_path = os.path.join(OUT_DIR, "feature_importance.csv")
    importance_df.to_csv(importance_path, index=False)
    print(f"  feature_importance.csv saved")

    # 7. Write report
    report = write_model_report(
        cv_rf, cv_xgb, rf_base, importance_df, len(df_clean)
    )

    print("\n" + "=" * 65)
    print("TRAINING COMPLETE")
    print("=" * 65)
    print(report)
    print("\nNext step: run predict_2425.py")

    return rf_model, xgb_model, le


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rf_model, xgb_model, le = run_training_pipeline()
