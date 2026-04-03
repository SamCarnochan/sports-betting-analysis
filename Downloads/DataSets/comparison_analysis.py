"""
comparison_analysis.py
======================
Sports Betting Analysis - Prediction vs Actual Comparison
Samuel Carnochan | 21014495 | UFCFXK-30-3

Compares the 2024-25 rolling predictions against actual Premier League results.
Produces all key metrics needed for the Results and Analysis report section.

INPUTS
------
  Model Outputs/predictions_2425.csv   : RF + XGB predictions with actuals
  Model Outputs/positive_ev_2425.csv   : filtered positive-EV bets

OUTPUTS  (written to Model Outputs/)
--------------------------------------
  comparison_report_2425.txt           : full comparison analysis report
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    log_loss, brier_score_loss
)
from scipy.stats import spearmanr

# ─────────────────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────────────────

_script_dir    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR      = os.path.join(_script_dir, "Model Outputs")
PREDICTIONS    = os.path.join(MODEL_DIR, "predictions_2425.csv")
POSITIVE_EV    = os.path.join(MODEL_DIR, "positive_ev_2425.csv")
REPORT_PATH    = os.path.join(MODEL_DIR, "comparison_report_2425.txt")


class TeeWriter:
    """Write to both stdout and a file simultaneously."""
    def __init__(self, filepath):
        self.file = open(filepath, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    def close(self):
        sys.stdout = self.stdout
        self.file.close()


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def run_comparison():

    tee = TeeWriter(REPORT_PATH)
    sys.stdout = tee

    # ─────────────────────────────────────────────────────
    # LOAD DATA
    # ─────────────────────────────────────────────────────

    df = pd.read_csv(PREDICTIONS)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)

    print("=" * 70)
    print("PREDICTION vs ACTUAL — 2024-25 PREMIER LEAGUE")
    print("Samuel Carnochan | 21014495 | UFCFXK-30-3")
    print("=" * 70)
    print(f"\nTotal fixtures: {len(df)}")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

    # ─────────────────────────────────────────────────────
    # 1. OVERALL ACCURACY
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("1. OVERALL ACCURACY")
    print("─" * 70)

    rf_acc = accuracy_score(df["actual_FTR"], df["rf_predicted"])
    xgb_acc = accuracy_score(df["actual_FTR"], df["xgb_predicted"])

    print(f"\n  Random Forest accuracy : {rf_acc:.4f}  ({rf_acc*100:.1f}%)")
    print(f"  XGBoost accuracy      : {xgb_acc:.4f}  ({xgb_acc*100:.1f}%)")

    actual_dist = df["actual_FTR"].value_counts()
    baseline_acc = actual_dist.max() / len(df)
    baseline_class = actual_dist.idxmax()
    print(f"\n  Baseline (always {baseline_class}) : {baseline_acc:.4f}  ({baseline_acc*100:.1f}%)")
    print(f"  RF lift over baseline    : +{(rf_acc - baseline_acc)*100:.1f} percentage points")

    for col in ["AvgH", "AvgD", "AvgA"]:
        df[f"implied_{col[-1]}"] = 1.0 / df[col]
    df["bookie_pred"] = df[["implied_H", "implied_D", "implied_A"]].idxmax(axis=1)
    df["bookie_pred"] = df["bookie_pred"].map({"implied_H": "H", "implied_D": "D", "implied_A": "A"})
    bookie_acc = accuracy_score(df["actual_FTR"], df["bookie_pred"])
    print(f"  Bookmaker implied acc    : {bookie_acc:.4f}  ({bookie_acc*100:.1f}%)")

    # ─────────────────────────────────────────────────────
    # 2. CONFUSION MATRIX
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("2. CONFUSION MATRIX (Random Forest)")
    print("─" * 70)

    labels = ["H", "D", "A"]
    cm = confusion_matrix(df["actual_FTR"], df["rf_predicted"], labels=labels)
    print(f"\n  Predicted ->  {'H':>6} {'D':>6} {'A':>6}")
    print(f"  Actual")
    for i, label in enumerate(labels):
        print(f"    {label}         {cm[i][0]:>6} {cm[i][1]:>6} {cm[i][2]:>6}")
    print(f"\n  Diagonal (correct): {np.trace(cm)} / {cm.sum()}")

    # ─────────────────────────────────────────────────────
    # 3. CLASSIFICATION REPORT
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("3. CLASSIFICATION REPORT (Random Forest)")
    print("─" * 70)

    report = classification_report(df["actual_FTR"], df["rf_predicted"],
                                    labels=labels, digits=4,
                                    target_names=["Home Win", "Draw", "Away Win"])
    print(f"\n{report}")

    # ─────────────────────────────────────────────────────
    # 4. RESULT DISTRIBUTION
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("4. RESULT DISTRIBUTION COMPARISON")
    print("─" * 70)

    pred_d = df["rf_predicted"].value_counts()
    print(f"\n  {'Outcome':<12} {'Actual':>8} {'Predicted':>10} {'Diff':>8}")
    print("  " + "-" * 40)
    for o in labels:
        a = actual_dist.get(o, 0)
        p = pred_d.get(o, 0)
        print(f"  {o:<12} {a:>8} {p:>10} {p-a:>+8}")

    # ─────────────────────────────────────────────────────
    # 5. ACCURACY BY CONFIDENCE BAND
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("5. ACCURACY BY CONFIDENCE BAND")
    print("─" * 70)

    df["correct"] = (df["rf_predicted"] == df["actual_FTR"]).astype(int)

    bands = [(0.0, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 1.01)]
    print(f"\n  {'Band':<15} {'Count':>7} {'Correct':>9} {'Accuracy':>10}")
    print("  " + "-" * 45)
    for lo, hi in bands:
        mask = (df["rf_confidence"] >= lo) & (df["rf_confidence"] < hi)
        subset = df[mask]
        if len(subset) > 0:
            acc = subset["correct"].mean()
            print(f"  {lo:.2f} - {hi:.2f}    {len(subset):>7} {subset['correct'].sum():>9} {acc:>10.1%}")

    # ─────────────────────────────────────────────────────
    # 6. ACCURACY BY MONTH
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("6. ACCURACY BY MONTH (error compounding check)")
    print("─" * 70)

    df["month"] = df["Date"].dt.to_period("M")
    monthly = df.groupby("month").agg(
        fixtures=("correct", "count"),
        correct=("correct", "sum"),
    ).reset_index()
    monthly["accuracy"] = monthly["correct"] / monthly["fixtures"]

    print(f"\n  {'Month':<12} {'Fixtures':>9} {'Correct':>9} {'Accuracy':>10}")
    print("  " + "-" * 45)
    for _, row in monthly.iterrows():
        print(f"  {str(row['month']):<12} {row['fixtures']:>9} {row['correct']:>9} {row['accuracy']:>10.1%}")

    # ─────────────────────────────────────────────────────
    # 7. ACCURACY BY TEAM
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("7. ACCURACY BY TEAM (top and bottom 5)")
    print("─" * 70)

    team_accs = []
    for team in sorted(df["HomeTeam"].unique()):
        mask = (df["HomeTeam"] == team) | (df["AwayTeam"] == team)
        subset = df[mask]
        acc = subset["correct"].mean()
        team_accs.append({"team": team, "matches": len(subset), "accuracy": acc,
                          "correct": subset["correct"].sum()})

    team_df = pd.DataFrame(team_accs).sort_values("accuracy", ascending=False)

    print(f"\n  Top 5 (most accurate):")
    for _, row in team_df.head(5).iterrows():
        print(f"    {row['team']:<20} {row['accuracy']:.1%}  ({row['correct']:.0f}/{row['matches']})")

    print(f"\n  Bottom 5 (least accurate):")
    for _, row in team_df.tail(5).iterrows():
        print(f"    {row['team']:<20} {row['accuracy']:.1%}  ({row['correct']:.0f}/{row['matches']})")

    # ─────────────────────────────────────────────────────
    # 8. ACCURACY BY ACTUAL OUTCOME
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("8. ACCURACY BY ACTUAL OUTCOME")
    print("─" * 70)

    home_matches = df[df["actual_FTR"] == "H"]
    away_matches = df[df["actual_FTR"] == "A"]
    draw_matches = df[df["actual_FTR"] == "D"]

    home_acc = (home_matches["rf_predicted"] == "H").mean()
    away_acc = (away_matches["rf_predicted"] == "A").mean()
    draw_acc = (draw_matches["rf_predicted"] == "D").mean()

    print(f"\n  When actual was Home Win: model predicted H {home_acc:.1%} of the time")
    print(f"  When actual was Away Win: model predicted A {away_acc:.1%} of the time")
    print(f"  When actual was Draw:     model predicted D {draw_acc:.1%} of the time")

    # ─────────────────────────────────────────────────────
    # 9. EXPECTED VALUE ANALYSIS
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("9. EXPECTED VALUE (EV) BETTING ANALYSIS")
    print("─" * 70)

    pos_ev = pd.read_csv(POSITIVE_EV)
    print(f"\n  Total positive EV opportunities: {len(pos_ev)} / 380 ({len(pos_ev)/380*100:.1f}%)")
    print(f"  Mean EV  : {pos_ev['best_ev_avg'].mean():.4f}")
    print(f"  Median EV: {pos_ev['best_ev_avg'].median():.4f}")

    pos_ev["ev_correct"] = pos_ev["best_ev_outcome"] == pos_ev["actual_FTR"]
    ev_hit_rate = pos_ev["ev_correct"].mean()
    print(f"\n  EV bet hit rate: {ev_hit_rate:.1%} ({pos_ev['ev_correct'].sum()}/{len(pos_ev)})")

    stake = 10.0
    total_staked = len(pos_ev) * stake
    returns = 0.0
    for _, row in pos_ev.iterrows():
        outcome = row["best_ev_outcome"]
        if outcome == row["actual_FTR"]:
            if outcome == "H":
                returns += stake * row["AvgH"]
            elif outcome == "D":
                returns += stake * row["AvgD"]
            elif outcome == "A":
                returns += stake * row["AvgA"]

    profit = returns - total_staked
    roi = profit / total_staked * 100

    print(f"\n  Flat-stake simulation (£{stake:.0f} per bet, market avg odds):")
    print(f"    Total staked  : £{total_staked:,.2f}")
    print(f"    Total returns : £{returns:,.2f}")
    print(f"    Profit/Loss   : £{profit:+,.2f}")
    print(f"    ROI           : {roi:+.1f}%")

    print(f"\n  EV bets by recommended outcome:")
    for outcome in ["H", "D", "A"]:
        subset = pos_ev[pos_ev["best_ev_outcome"] == outcome]
        if len(subset) > 0:
            hit = (subset["actual_FTR"] == outcome).sum()
            print(f"    {outcome}: {len(subset)} bets, {hit} won ({hit/len(subset)*100:.1f}% hit rate)")

    # ─────────────────────────────────────────────────────
    # 10. PROBABILITY CALIBRATION
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("10. PROBABILITY CALIBRATION CHECK")
    print("─" * 70)

    prob_bins = [(0.0, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5),
                 (0.5, 0.6), (0.6, 0.7), (0.7, 1.01)]

    print(f"\n  Home Win probability calibration:")
    print(f"  {'Prob Band':<15} {'Count':>7} {'Actual H%':>10} {'Mean Pred':>10}")
    print("  " + "-" * 45)
    for lo, hi in prob_bins:
        mask = (df["rf_prob_H"] >= lo) & (df["rf_prob_H"] < hi)
        subset = df[mask]
        if len(subset) > 5:
            actual_rate = (subset["actual_FTR"] == "H").mean()
            mean_pred = subset["rf_prob_H"].mean()
            print(f"  {lo:.1f} - {hi:.1f}      {len(subset):>7} {actual_rate:>10.1%} {mean_pred:>10.1%}")

    # ─────────────────────────────────────────────────────
    # 11. PROBABILISTIC SCORING METRICS
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("11. PROBABILISTIC SCORING METRICS")
    print("─" * 70)

    actual_onehot = pd.get_dummies(df["actual_FTR"])[["H", "D", "A"]].values
    pred_probs = df[["rf_prob_H", "rf_prob_D", "rf_prob_A"]].values
    pred_probs_clipped = np.clip(pred_probs, 1e-7, 1 - 1e-7)
    pred_probs_clipped = pred_probs_clipped / pred_probs_clipped.sum(axis=1, keepdims=True)

    ll = log_loss(actual_onehot, pred_probs_clipped)
    print(f"\n  Log Loss (RF)      : {ll:.4f}")
    print(f"  Log Loss (uniform) : {-np.log(1/3):.4f}  (baseline: always predict 33/33/33)")

    for i, label in enumerate(["H", "D", "A"]):
        bs = brier_score_loss(actual_onehot[:, i], pred_probs[:, i])
        print(f"  Brier Score ({label})    : {bs:.4f}")

    # ─────────────────────────────────────────────────────
    # 12. RF vs XGB COMPARISON
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("12. RANDOM FOREST vs XGBOOST")
    print("─" * 70)

    agree = (df["rf_predicted"] == df["xgb_predicted"]).mean()
    print(f"\n  Agreement rate : {agree:.1%}")
    print(f"  RF accuracy    : {rf_acc:.4f}")
    print(f"  XGB accuracy   : {xgb_acc:.4f}")

    disagree = df[df["rf_predicted"] != df["xgb_predicted"]]
    if len(disagree) > 0:
        rf_right = (disagree["rf_predicted"] == disagree["actual_FTR"]).sum()
        xgb_right = (disagree["xgb_predicted"] == disagree["actual_FTR"]).sum()
        neither = len(disagree) - rf_right - xgb_right
        print(f"\n  When models disagree ({len(disagree)} fixtures):")
        print(f"    RF correct  : {rf_right} ({rf_right/len(disagree)*100:.1f}%)")
        print(f"    XGB correct : {xgb_right} ({xgb_right/len(disagree)*100:.1f}%)")
        print(f"    Neither     : {neither} ({neither/len(disagree)*100:.1f}%)")

    # ─────────────────────────────────────────────────────
    # 13. PREDICTED vs ACTUAL LEAGUE TABLE
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("13. PREDICTED vs ACTUAL LEAGUE TABLE")
    print("─" * 70)

    def build_table(result_col, goals_h_col=None, goals_a_col=None):
        teams = sorted(df["HomeTeam"].unique())
        table = []
        for team in teams:
            hm = df[df["HomeTeam"] == team]
            am = df[df["AwayTeam"] == team]
            w = (hm[result_col] == "H").sum() + (am[result_col] == "A").sum()
            d = (hm[result_col] == "D").sum() + (am[result_col] == "D").sum()
            l = (hm[result_col] == "A").sum() + (am[result_col] == "H").sum()
            gf, ga = 0, 0
            if goals_h_col and goals_a_col:
                gf = hm[goals_h_col].sum() + am[goals_a_col].sum()
                ga = hm[goals_a_col].sum() + am[goals_h_col].sum()
            table.append({"team": team, "w": w, "d": d, "l": l,
                           "pts": w*3+d, "gf": int(gf), "ga": int(ga), "gd": int(gf-ga)})
        return pd.DataFrame(table).sort_values(["pts", "gd"], ascending=[False, False]).reset_index(drop=True)

    pred_table = build_table("rf_predicted")
    actual_table = build_table("actual_FTR", "actual_FTHG", "actual_FTAG")
    actual_pos = {row["team"]: i+1 for i, row in actual_table.iterrows()}

    print(f"\n  {'Pos':<4} {'Team':<20} {'Pred Pts':>9} {'Actual Pts':>11} {'Diff':>6} {'Act Pos':>8}")
    print("  " + "-" * 62)
    for i, row in pred_table.iterrows():
        team = row["team"]
        actual_pts_row = actual_table[actual_table["team"] == team].iloc[0]
        a_pos = actual_pos[team]
        diff = int(row["pts"] - actual_pts_row["pts"])
        print(f"  {i+1:<4} {team:<20} {int(row['pts']):>9} {int(actual_pts_row['pts']):>11} {diff:>+6} {a_pos:>8}")

    pred_positions = {row["team"]: i+1 for i, row in pred_table.iterrows()}
    teams_list = sorted(pred_positions.keys())
    pred_pos_list = [pred_positions[t] for t in teams_list]
    act_pos_list = [actual_pos[t] for t in teams_list]

    corr, pval = spearmanr(pred_pos_list, act_pos_list)
    print(f"\n  Spearman rank correlation : {corr:.4f} (p={pval:.6f})")

    mae_pts = np.mean([abs(pred_table[pred_table["team"]==t]["pts"].values[0] -
                            actual_table[actual_table["team"]==t]["pts"].values[0])
                        for t in teams_list])
    print(f"  Mean Absolute Error (pts) : {mae_pts:.1f}")

    mae_pos = np.mean([abs(pred_positions[t] - actual_pos[t]) for t in teams_list])
    print(f"  Mean Absolute Error (pos) : {mae_pos:.1f}")

    # ─────────────────────────────────────────────────────
    # 14. ACTUAL LEAGUE TABLE
    # ─────────────────────────────────────────────────────

    print("\n" + "─" * 70)
    print("14. ACTUAL 2024-25 FINAL LEAGUE TABLE")
    print("─" * 70)

    print(f"\n  {'Pos':<4} {'Team':<20} {'W':>4} {'D':>4} {'L':>4} {'GF':>5} {'GA':>5} {'GD':>5} {'Pts':>5}")
    print("  " + "-" * 58)
    for i, row in actual_table.iterrows():
        print(f"  {i+1:<4} {row['team']:<20} {row['w']:>4} {row['d']:>4} {row['l']:>4} "
              f"{row['gf']:>5} {row['ga']:>5} {row['gd']:>+5} {row['pts']:>5}")

    # ─────────────────────────────────────────────────────
    # DONE
    # ─────────────────────────────────────────────────────

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETE")
    print("=" * 70)

    tee.close()
    print(f"\n  Report saved -> {REPORT_PATH}")


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_comparison()
