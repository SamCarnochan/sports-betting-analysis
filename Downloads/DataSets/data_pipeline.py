"""
data_pipeline.py
================
Sports Betting Analysis - Data Pipeline
Samuel Carnochan | 21014495 | UFCFXK-30-3

Loads, merges, cleans, and engineers features from all sieved CSVs
(4x Premier League, 3x Championship) into a single analysis-ready DataFrame.

Changes from previous version:
  - DATA_DIR now points at 'Sieved Data' instead of 'Large DataSets'
  - SOURCE_FILES updated to sieved filenames and includes PL_2425
  - load_all_files skips empty files (CH_2122, CH_2223 have 0 rows by design)
  - Season column already present in sieved files — no longer set manually
  - All feature engineering logic unchanged

Outputs:
  - Cleaned Data/cleaned_matches.csv   : merged & cleaned data
  - Cleaned Data/featured_matches.csv  : full feature-engineered dataset
  - pipeline_report.txt                : data quality summary
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────────────────

_script_dir = os.path.dirname(os.path.abspath(__file__))

# CHANGED: reads from Sieved Data instead of Large DataSets
DATA_DIR   = os.path.join(_script_dir, "Sieved Data")
OUT_DIR    = os.path.join(_script_dir, "Cleaned Data")
REPORT_DIR = _script_dir

os.makedirs(OUT_DIR, exist_ok=True)

# Training data only: 2021-22 to 2023-24.
# PL_2425 is intentionally excluded — the 2024-25 season is the prediction
# target. Its fixture list is used separately by predict_2425.py (teams and
# matchups only, no results). Actual 2024-25 results are kept aside for
# later comparison and are never seen by the model during training.
SOURCE_FILES = {
    "PL_2122": ("PremierLeague-2122-sieved.csv",  "E0", "2021-22"),
    "PL_2223": ("PremierLeague-2223-sieved.csv",  "E0", "2022-23"),
    "PL_2324": ("PremierLeague-2324-sieved.csv",  "E0", "2023-24"),
    "CH_2122": ("Championship-2122-sieved.csv",   "E1", "2021-22"),
    "CH_2223": ("Championship-2223-sieved.csv",   "E1", "2022-23"),
    "CH_2324": ("Championship-2324-sieved.csv",   "E1", "2023-24"),
}

# Core columns — sieve already stripped extras but this acts as a safety net
KEEP_COLS = [
    "Div", "Season", "Date",
    "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",
    "HTHG", "HTAG", "HTR",
    "HS", "AS", "HST", "AST",
    "HC", "AC", "HF", "AF",
    "HY", "AY", "HR", "AR",
    "B365H", "B365D", "B365A",
    "AvgH",  "AvgD",  "AvgA",
    "MaxH",  "MaxD",  "MaxA",
]

# ELO constants
ELO_START = 1500   # Starting rating for any team never seen before
ELO_K     = 32     # K-factor (standard for club football)
ELO_HOME  = 100    # Home advantage offset in ELO space


# ─────────────────────────────────────────────────────────
# 1. LOAD & MERGE
# ─────────────────────────────────────────────────────────

def load_all_files(data_dir: str) -> pd.DataFrame:
    """
    Load all sieved CSVs and concatenate into one DataFrame.
    Empty files (CH_2122, CH_2223) are skipped automatically —
    they have 0 rows by design because the promoted teams were
    not in the Championship those seasons.
    """
    frames = []
    for key, (fname, div, season) in SOURCE_FILES.items():
        path = os.path.join(data_dir, fname)

        if not os.path.exists(path):
            print(f"  WARNING: {fname} not found — skipping.")
            continue

        df = pd.read_csv(path, low_memory=False)

        # CHANGED: skip empty files silently (0-row Championship files)
        if len(df) == 0:
            print(f"  Skipped  {fname:45s} -> 0 rows (expected)")
            continue

        # Overwrite Div and Season to guarantee consistency
        df["Div"]    = div
        df["Season"] = season

        # Safety net — keep only known columns
        cols = [c for c in KEEP_COLS if c in df.columns]
        df   = df[cols].copy()

        frames.append(df)
        print(f"  Loaded   {fname:45s} -> {len(df):>4} rows")

    merged = pd.concat(frames, ignore_index=True)
    print(f"\n  Total rows after merge: {len(merged)}")
    return merged


# ─────────────────────────────────────────────────────────
# 2. CLEAN
# ─────────────────────────────────────────────────────────

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Parse dates robustly (handles UK dd/mm/yyyy format)
    - Drop rows with missing core match info
    - Normalise team names
    - Encode FTR as numeric target (H=1, D=0, A=-1)
    - Ensure correct dtypes on all numeric columns
    """
    print("\n[2] Cleaning...")

    # ── 2a. Date parsing ──────────────────────────────────
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    bad_dates  = df["Date"].isna().sum()
    if bad_dates:
        print(f"  WARNING: {bad_dates} rows with unparseable dates -> dropped")
    df = df.dropna(subset=["Date"]).copy()
    df = df.sort_values("Date").reset_index(drop=True)

    # ── 2b. Drop rows missing essential result columns ────
    essential = ["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    before    = len(df)
    df        = df.dropna(subset=essential)
    print(f"  Dropped {before - len(df)} rows missing essential columns")

    # ── 2c. Normalise team names ──────────────────────────
    name_map = {
        "Man United":       "Man Utd",
        "Nott'm Forest":    "Nottm Forest",
        "Sheffield United": "Sheff Utd",
        "Sheffield Weds":   "Sheff Wed",
    }
    df["HomeTeam"] = df["HomeTeam"].replace(name_map)
    df["AwayTeam"] = df["AwayTeam"].replace(name_map)

    # ── 2d. Numeric dtypes ────────────────────────────────
    int_cols   = ["FTHG","FTAG","HTHG","HTAG","HS","AS","HST","AST",
                  "HC","AC","HF","AF","HY","AY","HR","AR"]
    float_cols = ["B365H","B365D","B365A","AvgH","AvgD","AvgA",
                  "MaxH","MaxD","MaxA"]

    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    for c in float_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Impute missing odds with column median (very few missing)
    for c in float_cols:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median())

    # ── 2e. Numeric FTR target ────────────────────────────
    ftr_map          = {"H": 1, "D": 0, "A": -1}
    df["FTR_numeric"] = df["FTR"].map(ftr_map)

    # ── 2f. Implied probabilities from Avg odds ───────────
    for side, col in [("H","AvgH"), ("D","AvgD"), ("A","AvgA")]:
        if col in df.columns:
            df[f"implied_{side}"] = 1.0 / df[col]

    if all(f"implied_{s}" in df.columns for s in ["H","D","A"]):
        total          = df["implied_H"] + df["implied_D"] + df["implied_A"]
        df["implied_H"] /= total
        df["implied_D"] /= total
        df["implied_A"] /= total

    # ── 2g. Goal totals ───────────────────────────────────
    df["total_goals"]     = df["FTHG"] + df["FTAG"]
    df["goal_diff"]       = df["FTHG"] - df["FTAG"]
    df["over_2_5_actual"] = (df["total_goals"] > 2.5).astype(int)

    print(f"  Clean complete. Rows remaining: {len(df)}")
    return df


# ─────────────────────────────────────────────────────────
# 3. ELO RATINGS
# ─────────────────────────────────────────────────────────

def _elo_expected(rating_a: float, rating_b: float) -> float:
    """Expected score for team A against team B."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def add_elo_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate ELO ratings for every team, updated after each match.
    Ratings are PROSPECTIVE - the rating shown is what each team had
    BEFORE the match, so they can be used as features without leakage.

    Ratings persist across seasons (a team's form carries over).
    Championship teams that are promoted bring their ELO with them.
    """
    print("\n[3] Computing ELO ratings...")

    ratings: dict[str, float] = {}
    home_elo_pre,  away_elo_pre  = [], []
    home_elo_post, away_elo_post = [], []

    for _, row in df.iterrows():
        ht = row["HomeTeam"]
        at = row["AwayTeam"]

        if ht not in ratings:
            ratings[ht] = ELO_START
        if at not in ratings:
            ratings[at] = ELO_START

        r_h = ratings[ht]
        r_a = ratings[at]

        home_elo_pre.append(r_h)
        away_elo_pre.append(r_a)

        result = row["FTR"]
        if result == "H":
            actual_h = 1.0
        elif result == "D":
            actual_h = 0.5
        else:
            actual_h = 0.0

        exp_h = _elo_expected(r_h + ELO_HOME, r_a)
        exp_a = 1.0 - exp_h

        ratings[ht] = r_h + ELO_K * (actual_h       - exp_h)
        ratings[at] = r_a + ELO_K * ((1 - actual_h) - exp_a)

        home_elo_post.append(ratings[ht])
        away_elo_post.append(ratings[at])

    df = df.copy()
    df["home_elo_pre"]  = home_elo_pre
    df["away_elo_pre"]  = away_elo_pre
    df["home_elo_post"] = home_elo_post
    df["away_elo_post"] = away_elo_post
    df["elo_diff"]      = df["home_elo_pre"] - df["away_elo_pre"]

    print(f"  ELO done. Unique teams tracked: {len(ratings)}")
    return df, ratings


# ─────────────────────────────────────────────────────────
# 4. ROLLING FORM FEATURES
# ─────────────────────────────────────────────────────────

def add_rolling_form(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    For each match, compute the last N matches' statistics for both teams.
    Uses only PAST matches to avoid data leakage.

    Features computed per team (home and away):
      - Points per game (W=3, D=1, L=0)
      - Goals scored per game
      - Goals conceded per game
      - Shots on target per game
      - Win/draw/loss streak (positive=wins, negative=losses)
    """
    print(f"\n[4] Computing rolling {window}-game form features...")

    team_history: dict[str, list] = {}

    def get_rolling_stats(team: str, as_home: bool, n: int) -> dict:
        """Return rolling stats from team's last n matches."""
        hist   = team_history.get(team, [])
        prefix = "h" if as_home else "a"
        if not hist:
            return {
                f"{prefix}_form_ppg":       1.0,
                f"{prefix}_form_gscored":   1.3,
                f"{prefix}_form_gconceded": 1.3,
                f"{prefix}_form_sot":       3.5,
                f"{prefix}_form_streak":    0,
                f"{prefix}_form_matches":   0,
            }
        recent    = hist[-n:]
        points    = [r["points"]    for r in recent]
        gscored   = [r["gscored"]   for r in recent]
        gconceded = [r["gconceded"] for r in recent]
        sot       = [r["sot"]       for r in recent]

        streak = 0
        for r in reversed(recent):
            if r["points"] == 3:
                if streak >= 0: streak += 1
                else: break
            elif r["points"] == 0:
                if streak <= 0: streak -= 1
                else: break
            else:
                break

        return {
            f"{prefix}_form_ppg":       np.mean(points),
            f"{prefix}_form_gscored":   np.mean(gscored),
            f"{prefix}_form_gconceded": np.mean(gconceded),
            f"{prefix}_form_sot":       np.mean(sot),
            f"{prefix}_form_streak":    streak,
            f"{prefix}_form_matches":   len(recent),
        }

    rows_out = []
    for _, row in df.iterrows():
        ht = row["HomeTeam"]
        at = row["AwayTeam"]

        h_stats = get_rolling_stats(ht, as_home=True,  n=window)
        a_stats = get_rolling_stats(at, as_home=False, n=window)
        rows_out.append({**h_stats, **a_stats})

        result = row["FTR"]
        h_pts  = 3 if result == "H" else (1 if result == "D" else 0)
        a_pts  = 3 if result == "A" else (1 if result == "D" else 0)

        for team, pts, gsc, gcc, sot_val in [
            (ht, h_pts, row["FTHG"], row["FTAG"], row.get("HST", 3)),
            (at, a_pts, row["FTAG"], row["FTHG"], row.get("AST", 3)),
        ]:
            if team not in team_history:
                team_history[team] = []
            team_history[team].append({
                "points":    pts,
                "gscored":   gsc,
                "gconceded": gcc,
                "sot":       sot_val,
            })

    form_df = pd.DataFrame(rows_out, index=df.index)
    df      = pd.concat([df, form_df], axis=1)

    df["form_ppg_diff"]       = df["h_form_ppg"]       - df["a_form_ppg"]
    df["form_gscored_diff"]   = df["h_form_gscored"]   - df["a_form_gscored"]
    df["form_gconceded_diff"] = df["h_form_gconceded"] - df["a_form_gconceded"]
    df["form_sot_diff"]       = df["h_form_sot"]       - df["a_form_sot"]

    print(f"  Rolling form done.")
    return df


# ─────────────────────────────────────────────────────────
# 5. HOME / AWAY SEASON STATS
# ─────────────────────────────────────────────────────────

def add_season_home_away_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Within each season, track cumulative home and away performance
    separately — home teams typically score more, so this split matters.
    Again computed prospectively (only past matches used).
    """
    print("\n[5] Computing season home/away split stats...")

    df                    = df.copy()
    df["home_season_ppg"] = np.nan
    df["away_season_ppg"] = np.nan

    for (season, div), grp in df.groupby(["Season", "Div"], sort=False):
        grp       = grp.sort_values("Date")
        team_home: dict[str, list] = {}
        team_away: dict[str, list] = {}

        for idx, row in grp.iterrows():
            ht  = row["HomeTeam"]
            at  = row["AwayTeam"]
            res = row["FTR"]

            h_home_pts = team_home.get(ht, [])
            a_away_pts = team_away.get(at, [])
            df.at[idx, "home_season_ppg"] = np.mean(h_home_pts) if h_home_pts else 1.0
            df.at[idx, "away_season_ppg"] = np.mean(a_away_pts) if a_away_pts else 1.0

            h_pts = 3 if res == "H" else (1 if res == "D" else 0)
            a_pts = 3 if res == "A" else (1 if res == "D" else 0)
            team_home.setdefault(ht, []).append(h_pts)
            team_away.setdefault(at, []).append(a_pts)

    df["home_away_ppg_diff"] = df["home_season_ppg"] - df["away_season_ppg"]
    print("  Season splits done.")
    return df


# ─────────────────────────────────────────────────────────
# 6. FINAL FEATURE SELECTION & LABEL ENCODING
# ─────────────────────────────────────────────────────────

def prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the final feature matrix ready for scikit-learn / XGBoost.
    Encodes team names as integers and assembles the feature columns list.
    """
    print("\n[6] Preparing model feature matrix...")
    from sklearn.preprocessing import LabelEncoder

    df = df.copy()

    le        = LabelEncoder()
    all_teams = pd.concat([df["HomeTeam"], df["AwayTeam"]]).unique()
    le.fit(all_teams)
    df["home_team_enc"] = le.transform(df["HomeTeam"])
    df["away_team_enc"] = le.transform(df["AwayTeam"])

    df["div_enc"] = (df["Div"] == "E1").astype(int)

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

    FEATURE_COLS      = [c for c in FEATURE_COLS if c in df.columns]
    df["feature_cols"] = str(FEATURE_COLS)

    print(f"  Feature columns: {len(FEATURE_COLS)}")
    print(f"  Features: {FEATURE_COLS}")
    return df, FEATURE_COLS


# ─────────────────────────────────────────────────────────
# 7. PIPELINE REPORT
# ─────────────────────────────────────────────────────────

def write_report(df: pd.DataFrame, elo_ratings: dict,
                 feature_cols: list, out_dir: str, report_dir: str = None):
    """Write a plain-text data quality and summary report."""
    save_dir = report_dir if report_dir else out_dir
    path     = os.path.join(save_dir, "pipeline_report.txt")
    lines    = []

    lines.append("=" * 60)
    lines.append("DATA PIPELINE REPORT")
    lines.append("Samuel Carnochan | UFCFXK-30-3")
    lines.append("=" * 60)
    lines.append(f"\nTotal matches in dataset : {len(df)}")
    lines.append(f"Date range               : {df['Date'].min().date()} -> {df['Date'].max().date()}")
    lines.append(f"Unique teams             : {len(elo_ratings)}")
    lines.append(f"Feature columns          : {len(feature_cols)}")
    lines.append("")

    lines.append("-" * 40)
    lines.append("BREAKDOWN BY DIVISION & SEASON")
    lines.append("-" * 40)
    breakdown = df.groupby(["Div","Season"]).size().reset_index(name="matches")
    for _, r in breakdown.iterrows():
        lines.append(f"  {r['Div']} | {r['Season']} : {r['matches']} matches")

    lines.append("")
    lines.append("-" * 40)
    lines.append("RESULT DISTRIBUTION (all matches)")
    lines.append("-" * 40)
    dist  = df["FTR"].value_counts()
    total = len(df)
    for outcome, count in dist.items():
        lines.append(f"  {outcome} : {count:>5}  ({100*count/total:.1f}%)")

    lines.append("")
    lines.append("-" * 40)
    lines.append("MISSING VALUES (feature columns)")
    lines.append("-" * 40)
    for col in feature_cols:
        if col in df.columns:
            n_miss = df[col].isna().sum()
            if n_miss > 0:
                lines.append(f"  {col:35s} : {n_miss} missing")
    lines.append("  (none listed = zero missing)")

    lines.append("")
    lines.append("-" * 40)
    lines.append("TOP 20 ELO RATINGS (final)")
    lines.append("-" * 40)
    top_elo = sorted(elo_ratings.items(), key=lambda x: -x[1])[:20]
    for rank, (team, rating) in enumerate(top_elo, 1):
        lines.append(f"  {rank:>2}. {team:25s} {rating:.1f}")

    lines.append("")
    lines.append("-" * 40)
    lines.append("AVERAGE GOALS PER GAME BY SEASON")
    lines.append("-" * 40)
    gpg = df.groupby(["Div","Season"])["total_goals"].mean()
    for (div, season), avg in gpg.items():
        lines.append(f"  {div} | {season} : {avg:.2f} goals/game")

    lines.append("")
    lines.append("-" * 40)
    lines.append("FEATURE COLUMN LIST")
    lines.append("-" * 40)
    for i, col in enumerate(feature_cols, 1):
        lines.append(f"  {i:>2}. {col}")

    report = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n  Report saved -> {path}")
    return report


# ─────────────────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────────────────

def run_pipeline(data_dir: str = DATA_DIR) -> tuple[pd.DataFrame, list]:
    """
    Execute the full pipeline and return (featured_df, feature_cols).
    Can be imported and called from model training scripts.
    """
    print("=" * 60)
    print("DATA PIPELINE STARTING")
    print("=" * 60)

    print("\n[1] Loading files...")
    df = load_all_files(data_dir)

    df = clean(df)

    df, elo_ratings = add_elo_ratings(df)

    df = add_rolling_form(df, window=5)

    df = add_season_home_away_splits(df)

    df, feature_cols = prepare_model_features(df)

    print("\n[7] Saving outputs...")

    clean_cols = [
        "Div","Season","Date","HomeTeam","AwayTeam",
        "FTHG","FTAG","FTR","FTR_numeric",
        "total_goals","goal_diff","over_2_5_actual",
        "implied_H","implied_D","implied_A",
        "B365H","B365D","B365A","AvgH","AvgD","AvgA",
    ]
    clean_cols = [c for c in clean_cols if c in df.columns]
    df[clean_cols].to_csv(
        os.path.join(OUT_DIR, "cleaned_matches.csv"), index=False
    )
    print(f"  Saved cleaned_matches.csv ({len(df)} rows, {len(clean_cols)} cols)")

    featured_cols = clean_cols + feature_cols + [
        "home_elo_pre","away_elo_pre","elo_diff",
        "home_elo_post","away_elo_post",
    ]
    featured_cols = list(dict.fromkeys(
        [c for c in featured_cols if c in df.columns]
    ))
    df[featured_cols].to_csv(
        os.path.join(OUT_DIR, "featured_matches.csv"), index=False
    )
    print(f"  Saved featured_matches.csv ({len(df)} rows, {len(featured_cols)} cols)")

    report = write_report(df, elo_ratings, feature_cols, OUT_DIR, REPORT_DIR)
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(report)

    return df, feature_cols


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    df, features = run_pipeline()
