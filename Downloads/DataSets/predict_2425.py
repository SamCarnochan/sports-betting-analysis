"""
predict_2425.py
===============
Sports Betting Analysis - 2024-25 Season Rolling Predictions
Samuel Carnochan | 21014495 | UFCFXK-30-3

PURPOSE
-------
Uses the Random Forest model trained on 2021-22, 2022-23, 2023-24 to
generate blind predictions for every 2024-25 Premier League fixture.

The model has never seen 2024-25 data. Predictions are made in
chronological order using a rolling approach:
  1. Build a feature vector from current ELO ratings and rolling form
  2. Feed it to the trained RF model -> probabilities for H / D / A
  3. Record the predicted outcome
  4. Update each team's ELO and form using the PREDICTED result
  5. Move to the next fixture using the updated stats

This means each prediction informs the next — errors compound forward
through the season. This is an acknowledged limitation and mirrors
how a real pre-season prediction tool would operate.

WHAT THIS SCRIPT USES FROM THE 2024-25 FILE
--------------------------------------------
  Used   : Date, HomeTeam, AwayTeam, B365H/D/A, AvgH/D/A
  IGNORED: FTR, FTHG, FTAG and all other result columns

The actual results are carried through to the output file for later
comparison but are NEVER read during the prediction loop.

PROMOTED TEAM ELO ADJUSTMENT
-----------------------------
Ipswich, Leicester and Southampton carry ELO ratings built from
Championship football. A flat 100-point deduction is applied before
the season starts to reflect that promoted teams consistently
underperform their Championship ELO against PL opposition.
With K=32, a run of 6-7 wins can recover the 100-point deduction.

INPUTS
------
  Cleaned Data/featured_matches.csv           : for ELO + form init
  Sieved Data/PremierLeague-2425-sieved.csv   : 2024-25 fixtures + odds
  Model Outputs/rf_model.pkl                  : trained Random Forest
  Model Outputs/xgb_model.pkl                 : trained XGBoost
  Model Outputs/label_encoder.pkl
  Model Outputs/feature_cols.pkl

OUTPUTS  (written to Model Outputs/)
--------------------------------------
  predictions_2425.csv     : all 380 fixtures with probabilities + EV
  positive_ev_2425.csv     : filtered positive-EV opportunities
  season_summary_2425.txt  : readable season report
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 0. PATHS
# ─────────────────────────────────────────────────────────────────────────────

_script_dir   = os.path.dirname(os.path.abspath(__file__))
FEATURED_CSV  = os.path.join(_script_dir, "Cleaned Data",  "featured_matches.csv")
FIXTURES_PATH = os.path.join(_script_dir, "Sieved Data",   "PremierLeague-2425-sieved.csv")
MODEL_DIR     = os.path.join(_script_dir, "Model Outputs")
OUT_DIR       = MODEL_DIR
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIG
# ─────────────────────────────────────────────────────────────────────────────

# Must match data_pipeline.py exactly
ELO_K       = 32
ELO_HOME    = 100
FORM_WINDOW = 5

# Applied before the season starts
PROMOTED_TEAMS = {
    "Ipswich":     100,
    "Leicester":   100,
    "Southampton": 100,
}

CLASS_ORDER = ["H", "D", "A"]

# EV filter thresholds
MIN_EV   = 0.05   # minimum 5% edge over the market
MIN_PROB = 0.45   # minimum model confidence in predicted outcome


# ─────────────────────────────────────────────────────────────────────────────
# 2. LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────

def load_models():
    """Load trained models saved by model_training.py."""
    print("[1] Loading trained models from Model Outputs/...")

    for fname in ["rf_model.pkl", "xgb_model.pkl",
                  "label_encoder.pkl", "feature_cols.pkl"]:
        if not os.path.exists(os.path.join(MODEL_DIR, fname)):
            raise FileNotFoundError(
                f"{fname} not found in {MODEL_DIR}\n"
                "Run model_training.py first."
            )

    rf_model  = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
    xgb_model = joblib.load(os.path.join(MODEL_DIR, "xgb_model.pkl"))
    le        = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    feat_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))

    print(f"    RF model loaded.")
    print(f"    XGB model loaded.")
    print(f"    Feature columns: {len(feat_cols)}")
    return rf_model, xgb_model, le, feat_cols


# ─────────────────────────────────────────────────────────────────────────────
# 3. INITIALISE ELO AND FORM FROM END OF TRAINING DATA
# ─────────────────────────────────────────────────────────────────────────────

def initialise_from_training():
    """
    Read featured_matches.csv (2021-22 to 2023-24) and extract:
      - Each team's final ELO rating (from their last match in training data)
      - Each team's last FORM_WINDOW match records

    These become the starting state for the 2024-25 rolling predictions.
    The promoted team ELO deduction is applied here.
    """
    print(f"\n[2] Initialising ELO and form from end of 2023-24...")

    if not os.path.exists(FEATURED_CSV):
        raise FileNotFoundError(
            f"featured_matches.csv not found at {FEATURED_CSV}\n"
            "Run data_pipeline.py first."
        )

    preds = pd.read_csv(FEATURED_CSV, parse_dates=["Date"])
    preds = preds.sort_values("Date").reset_index(drop=True)
    print(f"    Loaded {len(preds)} training matches")

    # ── Final ELO ─────────────────────────────────────────────────────────────
    elo_ratings = {}
    for _, row in preds.iterrows():
        elo_ratings[row["HomeTeam"]] = float(row["home_elo_post"])
        elo_ratings[row["AwayTeam"]] = float(row["away_elo_post"])

    # ── Apply promoted team deduction ─────────────────────────────────────────
    print("\n    Promoted team ELO adjustment (-100 points each):")
    for team, deduction in PROMOTED_TEAMS.items():
        if team in elo_ratings:
            before = elo_ratings[team]
            elo_ratings[team] -= deduction
            print(f"      {team:15s}  {before:.1f}  ->  {elo_ratings[team]:.1f}")
        else:
            elo_ratings[team] = 1500.0 - deduction
            print(f"      {team:15s}  not in training -> {elo_ratings[team]:.1f}")

    # ── Rolling form history ──────────────────────────────────────────────────
    team_history = {}
    for _, row in preds.iterrows():
        ht, at = row["HomeTeam"], row["AwayTeam"]
        res    = row["FTR"]
        h_pts  = 3 if res == "H" else (1 if res == "D" else 0)
        a_pts  = 3 if res == "A" else (1 if res == "D" else 0)

        for team, pts, gsc, gcc, sot in [
            (ht, h_pts, row["FTHG"], row["FTAG"], row.get("HST", 3.5)),
            (at, a_pts, row["FTAG"], row["FTHG"], row.get("AST", 3.5)),
        ]:
            if team not in team_history:
                team_history[team] = []
            team_history[team].append({
                "points":    pts,
                "gscored":   float(gsc),
                "gconceded": float(gcc),
                "sot":       float(sot) if pd.notna(sot) else 3.5,
            })

    # ── Season PPG trackers — reset for 2024-25 ───────────────────────────────
    home_season_pts = {t: [] for t in elo_ratings}
    away_season_pts = {t: [] for t in elo_ratings}

    # ── Team encoding map ─────────────────────────────────────────────────────
    all_teams    = sorted(set(preds["HomeTeam"].tolist() + preds["AwayTeam"].tolist()))
    team_enc_map = {team: i for i, team in enumerate(all_teams)}

    print(f"\n    ELO initialised for {len(elo_ratings)} teams")
    print(f"    Form history built for {len(team_history)} teams")

    return elo_ratings, team_history, home_season_pts, away_season_pts, team_enc_map


# ─────────────────────────────────────────────────────────────────────────────
# 4. LOAD 2024-25 FIXTURES
# ─────────────────────────────────────────────────────────────────────────────

def load_fixtures():
    """
    Load the sieved 2024-25 fixture list.
    Actual results are stored separately and never touched during predictions.
    """
    print(f"\n[3] Loading 2024-25 fixtures from Sieved Data/...")

    if not os.path.exists(FIXTURES_PATH):
        raise FileNotFoundError(
            f"2024-25 sieved fixture file not found at {FIXTURES_PATH}\n"
            "Run data_sieve.py first."
        )

    df = pd.read_csv(FIXTURES_PATH)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.sort_values("Date").reset_index(drop=True)

    print(f"    {len(df)} fixtures loaded")
    print(f"    Date range : {df['Date'].min().date()} to {df['Date'].max().date()}")

    # Store actual results separately — prediction loop never reads these
    actual_results = None
    if "FTR" in df.columns:
        actual_results = df[["FTR", "FTHG", "FTAG"]].copy()
        print(f"    Actual results stored separately for later comparison only.")

    return df, actual_results


# ─────────────────────────────────────────────────────────────────────────────
# 5. FEATURE VECTOR BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_row(home_team, away_team, elo_ratings, team_history,
                       home_season_pts, away_season_pts, team_enc_map,
                       avg_h, avg_d, avg_a, feat_cols):
    """
    Construct the 26-feature vector for one fixture.
    Mirrors data_pipeline.py feature engineering exactly.
    """
    home_elo = elo_ratings.get(home_team, 1500.0)
    away_elo = elo_ratings.get(away_team, 1500.0)

    def get_form(team, prefix):
        hist   = team_history.get(team, [])
        recent = hist[-FORM_WINDOW:] if hist else []
        if not recent:
            return {f"{prefix}_form_ppg": 1.0, f"{prefix}_form_gscored": 1.3,
                    f"{prefix}_form_gconceded": 1.3, f"{prefix}_form_sot": 3.5,
                    f"{prefix}_form_streak": 0}
        pts = [r["points"] for r in recent]
        gs  = [r["gscored"] for r in recent]
        gc  = [r["gconceded"] for r in recent]
        sot = [r["sot"] for r in recent]
        streak = 0
        for r in reversed(recent):
            if r["points"] == 3:
                if streak >= 0: streak += 1
                else: break
            elif r["points"] == 0:
                if streak <= 0: streak -= 1
                else: break
            else: break
        return {f"{prefix}_form_ppg": np.mean(pts), f"{prefix}_form_gscored": np.mean(gs),
                f"{prefix}_form_gconceded": np.mean(gc), f"{prefix}_form_sot": np.mean(sot),
                f"{prefix}_form_streak": streak}

    hf = get_form(home_team, "h")
    af = get_form(away_team, "a")

    h_home_pts   = home_season_pts.get(home_team, [])
    a_away_pts   = away_season_pts.get(away_team, [])
    home_szn_ppg = np.mean(h_home_pts) if h_home_pts else 1.0
    away_szn_ppg = np.mean(a_away_pts) if a_away_pts else 1.0

    raw_H = 1.0 / avg_h if avg_h and avg_h > 1.0 else 0.333
    raw_D = 1.0 / avg_d if avg_d and avg_d > 1.0 else 0.333
    raw_A = 1.0 / avg_a if avg_a and avg_a > 1.0 else 0.333
    tot   = raw_H + raw_D + raw_A

    fm = {
        "home_elo_pre":        home_elo,
        "away_elo_pre":        away_elo,
        "elo_diff":            home_elo - away_elo,
        "h_form_ppg":          hf["h_form_ppg"],
        "a_form_ppg":          af["a_form_ppg"],
        "form_ppg_diff":       hf["h_form_ppg"]       - af["a_form_ppg"],
        "h_form_gscored":      hf["h_form_gscored"],
        "a_form_gscored":      af["a_form_gscored"],
        "form_gscored_diff":   hf["h_form_gscored"]   - af["a_form_gscored"],
        "h_form_gconceded":    hf["h_form_gconceded"],
        "a_form_gconceded":    af["a_form_gconceded"],
        "form_gconceded_diff": hf["h_form_gconceded"] - af["a_form_gconceded"],
        "h_form_sot":          hf["h_form_sot"],
        "a_form_sot":          af["a_form_sot"],
        "form_sot_diff":       hf["h_form_sot"]       - af["a_form_sot"],
        "h_form_streak":       hf["h_form_streak"],
        "a_form_streak":       af["a_form_streak"],
        "home_season_ppg":     home_szn_ppg,
        "away_season_ppg":     away_szn_ppg,
        "home_away_ppg_diff":  home_szn_ppg - away_szn_ppg,
        "home_team_enc":       team_enc_map.get(home_team, 0),
        "away_team_enc":       team_enc_map.get(away_team, 0),
        "div_enc":             0,
        "implied_H":           raw_H / tot,
        "implied_D":           raw_D / tot,
        "implied_A":           raw_A / tot,
    }

    return np.array([[fm.get(c, 0.0) for c in feat_cols]])


# ─────────────────────────────────────────────────────────────────────────────
# 6. ELO UPDATE  (predicted result only)
# ─────────────────────────────────────────────────────────────────────────────

def _elo_expected(a, b):
    return 1.0 / (1.0 + 10 ** ((b - a) / 400.0))


def update_elo(elo_ratings, home_team, away_team, predicted_result):
    rh = elo_ratings.get(home_team, 1500.0)
    ra = elo_ratings.get(away_team, 1500.0)
    ah = 1.0 if predicted_result == "H" else (0.5 if predicted_result == "D" else 0.0)
    exp_h = _elo_expected(rh + ELO_HOME, ra)
    elo_ratings[home_team] = rh + ELO_K * (ah       - exp_h)
    elo_ratings[away_team] = ra + ELO_K * ((1 - ah) - (1 - exp_h))


# ─────────────────────────────────────────────────────────────────────────────
# 7. FORM UPDATE  (predicted result; goals/SoT use rolling average proxy)
# ─────────────────────────────────────────────────────────────────────────────

def update_form(team_history, home_season_pts, away_season_pts,
                home_team, away_team, predicted_result):
    """
    Update rolling form using predicted result for points/streak.
    Goals and SoT use rolling average proxy — actual stats are unknown
    before a match is played. This is an acknowledged limitation.
    """
    h_pts = 3 if predicted_result == "H" else (1 if predicted_result == "D" else 0)
    a_pts = 3 if predicted_result == "A" else (1 if predicted_result == "D" else 0)

    for team, pts, is_home in [(home_team, h_pts, True), (away_team, a_pts, False)]:
        hist   = team_history.get(team, [])
        recent = hist[-FORM_WINDOW:] if hist else []
        team_history.setdefault(team, []).append({
            "points":    pts,
            "gscored":   np.mean([r["gscored"]   for r in recent]) if recent else 1.3,
            "gconceded": np.mean([r["gconceded"] for r in recent]) if recent else 1.3,
            "sot":       np.mean([r["sot"]       for r in recent]) if recent else 3.5,
        })
        if is_home: home_season_pts.setdefault(team, []).append(pts)
        else:       away_season_pts.setdefault(team, []).append(pts)


# ─────────────────────────────────────────────────────────────────────────────
# 8. EV CALCULATION
# ─────────────────────────────────────────────────────────────────────────────

def ev(model_prob, decimal_odds):
    """EV = (Model Probability x Bookmaker Decimal Odds) - 1"""
    if decimal_odds and decimal_odds > 1.0 and not np.isnan(decimal_odds):
        return round((model_prob * decimal_odds) - 1.0, 4)
    return np.nan


# ─────────────────────────────────────────────────────────────────────────────
# 9. MAIN PREDICTION LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_predictions():
    print("=" * 65)
    print("2024-25 PREMIER LEAGUE — ROLLING PREDICTIONS")
    print("Samuel Carnochan | UFCFXK-30-3")
    print("=" * 65)

    rf_model, xgb_model, le, feat_cols = load_models()
    class_to_idx = {cls: idx for idx, cls in enumerate(le.classes_)}

    elo_ratings, team_history, home_season_pts, away_season_pts, team_enc_map = \
        initialise_from_training()

    fixtures, actual_results = load_fixtures()

    print(f"\n[4] Running rolling predictions ({len(fixtures)} fixtures)...")
    print(f"    Predicted result feeds into next match — no actual results used.\n")

    results = []

    for i, row in fixtures.iterrows():
        home  = row["HomeTeam"]
        away  = row["AwayTeam"]
        b365h = float(row.get("B365H", np.nan))
        b365d = float(row.get("B365D", np.nan))
        b365a = float(row.get("B365A", np.nan))
        avgh  = float(row.get("AvgH",  np.nan))
        avgd  = float(row.get("AvgD",  np.nan))
        avga  = float(row.get("AvgA",  np.nan))

        home_elo_pre = elo_ratings.get(home, 1500.0)
        away_elo_pre = elo_ratings.get(away, 1500.0)

        X = build_feature_row(
            home, away, elo_ratings, team_history,
            home_season_pts, away_season_pts, team_enc_map,
            avgh, avgd, avga, feat_cols
        )

        # RF
        rfp      = rf_model.predict_proba(X)[0]
        rf_pred  = le.inverse_transform([int(np.argmax(rfp))])[0]
        rf_conf  = float(rfp[np.argmax(rfp)])
        rf_H     = float(rfp[class_to_idx["H"]])
        rf_D     = float(rfp[class_to_idx["D"]])
        rf_A     = float(rfp[class_to_idx["A"]])

        # XGB
        xgp      = xgb_model.predict_proba(X)[0]
        xgb_pred = le.inverse_transform([int(np.argmax(xgp))])[0]
        xgb_H    = float(xgp[class_to_idx["H"]])
        xgb_D    = float(xgp[class_to_idx["D"]])
        xgb_A    = float(xgp[class_to_idx["A"]])

        # EV
        ev_avg = {"H": ev(rf_H, avgh), "D": ev(rf_D, avgd), "A": ev(rf_A, avga)}
        ev_clean = {k: v for k, v in ev_avg.items()
                    if isinstance(v, float) and not np.isnan(v)}
        best_out = max(ev_clean, key=ev_clean.get) if ev_clean else None
        best_val = ev_clean.get(best_out, np.nan)

        results.append({
            "Date":            row["Date"].strftime("%d/%m/%Y"),
            "HomeTeam":        home,
            "AwayTeam":        away,
            "home_elo_pre":    round(home_elo_pre, 1),
            "away_elo_pre":    round(away_elo_pre, 1),
            "elo_diff":        round(home_elo_pre - away_elo_pre, 1),
            "rf_prob_H":       round(rf_H, 4),
            "rf_prob_D":       round(rf_D, 4),
            "rf_prob_A":       round(rf_A, 4),
            "rf_predicted":    rf_pred,
            "rf_confidence":   round(rf_conf, 4),
            "xgb_prob_H":      round(xgb_H, 4),
            "xgb_prob_D":      round(xgb_D, 4),
            "xgb_prob_A":      round(xgb_A, 4),
            "xgb_predicted":   xgb_pred,
            "B365H": b365h, "B365D": b365d, "B365A": b365a,
            "AvgH":  avgh,  "AvgD":  avgd,  "AvgA":  avga,
            "rf_ev_b365_H":    ev(rf_H, b365h),
            "rf_ev_b365_D":    ev(rf_D, b365d),
            "rf_ev_b365_A":    ev(rf_A, b365a),
            "rf_ev_avg_H":     ev(rf_H, avgh),
            "rf_ev_avg_D":     ev(rf_D, avgd),
            "rf_ev_avg_A":     ev(rf_A, avga),
            "best_ev_outcome": best_out,
            "best_ev_avg":     round(best_val, 4) if best_out else np.nan,
            # Actual results — for LATER COMPARISON ONLY
            "actual_FTR":      actual_results.iloc[i]["FTR"]  if actual_results is not None else None,
            "actual_FTHG":     actual_results.iloc[i]["FTHG"] if actual_results is not None else None,
            "actual_FTAG":     actual_results.iloc[i]["FTAG"] if actual_results is not None else None,
        })

        if (i + 1) % 50 == 0:
            print(f"    Predicted {i+1}/380...")

        # Update state using PREDICTED result — never the actual result
        update_elo(elo_ratings, home, away, rf_pred)
        update_form(team_history, home_season_pts, away_season_pts,
                    home, away, rf_pred)

    print(f"    Done.\n")
    return pd.DataFrame(results), elo_ratings


# ─────────────────────────────────────────────────────────────────────────────
# 10. FILTER POSITIVE EV
# ─────────────────────────────────────────────────────────────────────────────

def filter_positive_ev(df):
    if "best_ev_avg" not in df.columns:
        return pd.DataFrame()
    filtered = df[
        (df["best_ev_avg"] > MIN_EV) &
        (df["rf_confidence"] >= MIN_PROB)
    ].copy().sort_values("best_ev_avg", ascending=False).reset_index(drop=True)

    keep = ["Date", "HomeTeam", "AwayTeam", "rf_predicted", "rf_confidence",
            "best_ev_outcome", "best_ev_avg",
            "rf_prob_H", "rf_prob_D", "rf_prob_A",
            "AvgH", "AvgD", "AvgA", "B365H", "B365D", "B365A", "actual_FTR"]
    return filtered[[c for c in keep if c in filtered.columns]]


# ─────────────────────────────────────────────────────────────────────────────
# 11. SEASON SUMMARY REPORT
# ─────────────────────────────────────────────────────────────────────────────

def write_season_report(df, elo_final, pos_ev_df):
    path  = os.path.join(OUT_DIR, "season_summary_2425.txt")
    lines = []

    lines.append("=" * 65)
    lines.append("2024-25 PREMIER LEAGUE — PREDICTED SEASON SUMMARY")
    lines.append("Samuel Carnochan | UFCFXK-30-3")
    lines.append("=" * 65)
    lines.append("\nModel  : Random Forest trained on 2021-22, 2022-23, 2023-24")
    lines.append("Method : Rolling forward predictions")
    lines.append("ELO adj: Ipswich, Leicester, Southampton each -100 pts")

    lines.append("\n" + "─" * 65)
    lines.append("PREDICTED RESULT DISTRIBUTION")
    lines.append("─" * 65)
    dist = df["rf_predicted"].value_counts()
    for o in CLASS_ORDER:
        c = dist.get(o, 0)
        lines.append(f"  {o}: {c:>4}  ({c/len(df)*100:.1f}%)")

    lines.append("\n" + "─" * 65)
    lines.append("PREDICTED POINTS TABLE")
    lines.append("─" * 65)
    teams = sorted(df["HomeTeam"].unique())
    table = []
    for team in teams:
        hm = df[df["HomeTeam"] == team]
        am = df[df["AwayTeam"] == team]
        w  = (hm["rf_predicted"] == "H").sum() + (am["rf_predicted"] == "A").sum()
        d  = (hm["rf_predicted"] == "D").sum() + (am["rf_predicted"] == "D").sum()
        l  = (hm["rf_predicted"] == "A").sum() + (am["rf_predicted"] == "H").sum()
        table.append((team, w*3+d, w, d, l))
    table.sort(key=lambda x: -x[1])
    lines.append(f"\n  {'Pos':<4} {'Team':<22} {'W':>4} {'D':>4} {'L':>4} {'Pts':>5}")
    lines.append("  " + "-" * 45)
    for pos, (team, pts, w, d, l) in enumerate(table, 1):
        marker = " <- Promoted" if team in PROMOTED_TEAMS else ""
        lines.append(f"  {pos:<4} {team:<22} {w:>4} {d:>4} {l:>4} {pts:>5}{marker}")

    lines.append("\n" + "─" * 65)
    lines.append("PREDICTED END-OF-SEASON ELO RANKINGS")
    lines.append("─" * 65)
    elo_pl = sorted([(t, elo_final[t]) for t in teams if t in elo_final],
                    key=lambda x: -x[1])
    for rank, (team, elo) in enumerate(elo_pl, 1):
        marker = " <- Promoted" if team in PROMOTED_TEAMS else ""
        lines.append(f"  {rank:>2}. {team:<22}  {elo:.1f}{marker}")

    lines.append("\n" + "─" * 65)
    lines.append("MODEL CONFIDENCE SUMMARY")
    lines.append("─" * 65)
    lines.append(f"  Mean confidence   : {df['rf_confidence'].mean():.4f}")
    lines.append(f"  High conf (>0.60) : {(df['rf_confidence'] > 0.60).sum()} fixtures")
    lines.append(f"  Low conf  (<0.40) : {(df['rf_confidence'] < 0.40).sum()} fixtures")

    lines.append("\n" + "─" * 65)
    lines.append(f"POSITIVE EV OPPORTUNITIES  (EV>{MIN_EV}, confidence>={MIN_PROB})")
    lines.append("─" * 65)
    lines.append(f"  Total : {len(pos_ev_df)} of 380  ({len(pos_ev_df)/380*100:.1f}%)")
    if len(pos_ev_df) > 0:
        lines.append(f"  Mean EV : {pos_ev_df['best_ev_avg'].mean():.4f}")
        lines.append(f"  Max EV  : {pos_ev_df['best_ev_avg'].max():.4f}")
        lines.append(f"\n  Top 15 value opportunities:")
        lines.append(f"  {'Date':<12} {'Home':<18} {'Away':<18} "
                     f"{'Pred':>5} {'Conf':>6} {'Out':>5} {'EV':>7}")
        lines.append("  " + "-" * 72)
        for _, r in pos_ev_df.head(15).iterrows():
            lines.append(
                f"  {r['Date']:<12} {r['HomeTeam']:<18} {r['AwayTeam']:<18} "
                f"{r['rf_predicted']:>5} {r['rf_confidence']:>6.4f} "
                f"{r['best_ev_outcome']:>5} {r['best_ev_avg']:>7.4f}"
            )

    lines.append("\n" + "─" * 65)
    lines.append("LIMITATION NOTE")
    lines.append("─" * 65)
    lines.append(
        "  Goals/SoT used in form updates are rolling averages from\n"
        "  prior matches rather than actual match stats, as actual stats\n"
        "  are unknown before a match is played. Prediction errors also\n"
        "  compound forward as each prediction feeds into the next.\n"
        "  Both limitations are discussed in the Project Evaluation."
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Season summary saved  -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 12. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    df_out, elo_final = run_predictions()

    dist = df_out["rf_predicted"].value_counts()
    print("=" * 65)
    print("PREDICTION SUMMARY")
    print("=" * 65)
    for o in CLASS_ORDER:
        c = dist.get(o, 0)
        print(f"  {o}: {c:>4}  ({c/380*100:.1f}%)")
    print(f"\n  Avg RF confidence : {df_out['rf_confidence'].mean():.4f}")

    pos_ev_df = filter_positive_ev(df_out)
    print(f"  Positive EV bets  : {len(pos_ev_df)}/380 ({len(pos_ev_df)/380*100:.1f}%)")

    print("\n[5] Saving outputs...")

    pred_path = os.path.join(OUT_DIR, "predictions_2425.csv")
    df_out.to_csv(pred_path, index=False)
    print(f"  predictions_2425.csv  -> {pred_path}")

    if len(pos_ev_df) > 0:
        ev_path = os.path.join(OUT_DIR, "positive_ev_2425.csv")
        pos_ev_df.to_csv(ev_path, index=False)
        print(f"  positive_ev_2425.csv  -> {ev_path}")

    write_season_report(df_out, elo_final, pos_ev_df)

    print("\n" + "=" * 65)
    print("DONE")
    print("=" * 65)
    print("\nNote: actual_FTR column in predictions_2425.csv holds real")
    print("results for later comparison — run your comparison script when ready.")

    return df_out, pos_ev_df


if __name__ == "__main__":
    predictions, ev_bets = main()
