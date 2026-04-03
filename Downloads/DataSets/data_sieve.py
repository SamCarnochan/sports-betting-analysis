"""
data_sieve.py
=============
Sports Betting Analysis - Data Sieve
Samuel Carnochan | 21014495 | UFCFXK-30-3

PURPOSE
-------
Reduces the raw CSVs (106 columns each) down to only the data
needed to build a model predicting the 2024-25 Premier League season,
with the 2024-25 season itself included for later comparison.

TWO FILTERS APPLIED
-------------------

1. ROW FILTER

   Premier League (E0) — all four seasons kept in full:
     Every match involves PL-level teams so all rows are relevant.

   Championship (E1) — only matches involving promoted teams kept:
     The three teams promoted to the 2024-25 PL are Ipswich, Leicester,
     and Southampton. Only their Championship matches are retained so
     the model can build ELO and form history for them going into the
     new PL season. All other Championship matches are discarded.

   Note on why CH 2021-22 and CH 2022-23 produce zero rows:
     In 2021-22 and 2022-23, Leicester and Southampton were both still
     in the PL (their data is captured in the PL files for those years),
     and Ipswich were in League One — not the Championship at all.
     All three only appeared together in the Championship during 2023-24,
     which is the only Championship file that contributes rows.
     Zero-row Championship files are saved with headers only and are
     safely ignored by data_pipeline.py.

2. COLUMN FILTER

   Each raw file has 106 columns. Most are redundant bookmaker lines
   duplicating odds across multiple providers. Only 30 are kept:

   Identity  : Div, Date, HomeTeam, AwayTeam
   Results   : FTHG, FTAG, FTR, HTHG, HTAG, HTR
   Performance: HS, AS, HST, AST, HC, AC, HF, AF, HY, AY, HR, AR
   Odds      : B365H/D/A  (fixed benchmark)
               AvgH/D/A   (market average — used in EV calculations)
               MaxH/D/A   (best available — upper bound)

   Dropped (~76 columns):
     BWH/D/A, IWH/D/A, WHH/D/A, VCH/D/A   (redundant bookmakers)
     PSH/D/A and all closing line variants  (*CH, *CD, *CA)
     Over/Under lines  (B365>2.5, Avg>2.5 etc.)
     Asian Handicap lines  (AHh, B365AHH, PAHH etc.)
     Time, Referee  (not used in modelling)

FOLDER STRUCTURE
----------------
DataSets/                         <- this script lives here
  Large DataSets/
    PremierLeague-2122.csv
    PremierLeague-2223.csv
    PremierLeague-2324.csv
    PremierLeague-2425.csv
    Championship-2122.csv
    Championship-2223.csv
    Championship-2324.csv
  Sieved Data/                    <- created automatically if missing
  data_sieve.py                   <- this file
  data_pipeline.py
  model_training.py

OUTPUTS  (written to DataSets/Sieved Data/)
-------------------------------------------
  PremierLeague-2122-sieved.csv   380 rows
  PremierLeague-2223-sieved.csv   380 rows
  PremierLeague-2324-sieved.csv   380 rows
  PremierLeague-2425-sieved.csv   380 rows
  Championship-2122-sieved.csv      0 rows  (see note above)
  Championship-2223-sieved.csv      0 rows  (see note above)
  Championship-2324-sieved.csv    132 rows  (Ipswich, Leicester, Southampton)
  sieve_report.txt

NEXT STEP
---------
Update SOURCE_FILES in data_pipeline.py to point at the Sieved Data
folder instead of Large DataSets, then re-run data_pipeline.py to
rebuild cleaned_matches.csv and featured_matches.csv.
"""

import os
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# 0. PATHS
# ─────────────────────────────────────────────────────────────────────────────

_script_dir = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(_script_dir, "Large DataSets")
OUT_DIR     = os.path.join(_script_dir, "Sieved Data")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. SOURCE FILES
# ─────────────────────────────────────────────────────────────────────────────

SOURCE_FILES = {
    "PL_2122": ("PremierLeague-2122.csv",  "E0", "2021-22"),
    "PL_2223": ("PremierLeague-2223.csv",  "E0", "2022-23"),
    "PL_2324": ("PremierLeague-2324.csv",  "E0", "2023-24"),
    "PL_2425": ("PremierLeague-2425.csv",  "E0", "2024-25"),
    "CH_2122": ("Championship-2122.csv",   "E1", "2021-22"),
    "CH_2223": ("Championship-2223.csv",   "E1", "2022-23"),
    "CH_2324": ("Championship-2324.csv",   "E1", "2023-24"),
}

# ─────────────────────────────────────────────────────────────────────────────
# 2. COLUMNS TO KEEP
# ─────────────────────────────────────────────────────────────────────────────

KEEP_COLS = [
    # Match identity
    "Div",
    "Date",
    "HomeTeam",
    "AwayTeam",
    # Full-time result
    "FTHG",
    "FTAG",
    "FTR",
    # Half-time result
    "HTHG",
    "HTAG",
    "HTR",
    # Performance metrics (used in rolling form features)
    "HS",       # Home Shots
    "AS",       # Away Shots
    "HST",      # Home Shots on Target
    "AST",      # Away Shots on Target
    "HC",       # Home Corners
    "AC",       # Away Corners
    "HF",       # Home Fouls
    "AF",       # Away Fouls
    "HY",       # Home Yellow Cards
    "AY",       # Away Yellow Cards
    "HR",       # Home Red Cards
    "AR",       # Away Red Cards
    # Bookmaker odds — three sets only
    "B365H",    # Bet365 Home win
    "B365D",    # Bet365 Draw
    "B365A",    # Bet365 Away win
    "AvgH",     # Market average Home win  (primary EV comparison)
    "AvgD",     # Market average Draw
    "AvgA",     # Market average Away win
    "MaxH",     # Best available Home win
    "MaxD",     # Best available Draw
    "MaxA",     # Best available Away win
]

# ─────────────────────────────────────────────────────────────────────────────
# 3. PROMOTED TEAMS
# ─────────────────────────────────────────────────────────────────────────────

# Only Championship matches involving these teams are retained.
# These are the three sides promoted to the 2024-25 Premier League.
PROMOTED_TEAMS = {"Ipswich", "Leicester", "Southampton"}

# ─────────────────────────────────────────────────────────────────────────────
# 4. SIEVE A SINGLE FILE
# ─────────────────────────────────────────────────────────────────────────────

def sieve_file(key: str, filename: str, div: str, season: str) -> dict:
    """
    Load one raw CSV, apply row and column filters, save the result.
    Returns a summary dict used to build the sieve report.
    """
    path = os.path.join(DATA_DIR, filename)
    print(f"\n  [{key}]  {filename}")

    if not os.path.exists(path):
        print(f"    !! File not found — skipping.")
        print(f"       Expected path: {path}")
        return {"key": key, "filename": filename, "error": "File not found"}

    df = pd.read_csv(path, low_memory=False)
    raw_rows = len(df)
    raw_cols = len(df.columns)
    print(f"    Loaded:  {raw_rows} rows  x  {raw_cols} cols")

    # ── Row filter ────────────────────────────────────────────────────────────
    if div == "E0":
        df_rows  = df.copy()
        row_note = "All matches kept (Premier League)"

    else:
        mask     = (
            df["HomeTeam"].isin(PROMOTED_TEAMS) |
            df["AwayTeam"].isin(PROMOTED_TEAMS)
        )
        df_rows  = df[mask].copy()
        found    = sorted(
            PROMOTED_TEAMS & (
                set(df_rows["HomeTeam"].tolist()) |
                set(df_rows["AwayTeam"].tolist())
            )
        )
        if found:
            row_note = f"Kept matches involving: {found}"
        else:
            row_note = (
                "No promoted teams present in this season "
                "(Leicester/Southampton were in PL; Ipswich were in League One)"
            )

    rows_kept    = len(df_rows)
    rows_dropped = raw_rows - rows_kept
    print(f"    Rows:    {raw_rows} -> {rows_kept}  (dropped {rows_dropped})")
    print(f"    Note:    {row_note}")

    # ── Column filter ─────────────────────────────────────────────────────────
    cols_kept    = [c for c in KEEP_COLS if c in df_rows.columns]
    cols_missing = [c for c in KEEP_COLS if c not in df_rows.columns]
    cols_dropped = [c for c in df_rows.columns if c not in KEEP_COLS]

    df_sieved = df_rows[cols_kept].copy()
    print(f"    Cols:    {raw_cols} -> {len(cols_kept) + 1}  "
          f"(+1 for Season tag, dropped {len(cols_dropped)})")

    if cols_missing:
        print(f"    Missing: {cols_missing}  (not in this file — skipped)")

    # ── Add Season tag as first column ────────────────────────────────────────
    df_sieved.insert(0, "Season", season)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_name = filename.replace(".csv", "-sieved.csv")
    out_path = os.path.join(OUT_DIR, out_name)
    df_sieved.to_csv(out_path, index=False)
    print(f"    Saved -> {out_name}")

    return {
        "key":          key,
        "filename":     filename,
        "div":          div,
        "season":       season,
        "raw_rows":     raw_rows,
        "raw_cols":     raw_cols,
        "rows_kept":    rows_kept,
        "rows_dropped": rows_dropped,
        "cols_kept":    len(cols_kept) + 1,
        "cols_dropped": len(cols_dropped),
        "cols_missing": cols_missing,
        "row_note":     row_note,
        "output":       out_name,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. SIEVE REPORT
# ─────────────────────────────────────────────────────────────────────────────

def write_report(stats: list):
    """Write a plain-text summary of everything kept and dropped."""
    path = os.path.join(OUT_DIR, "sieve_report.txt")
    lines = []

    lines.append("=" * 65)
    lines.append("DATA SIEVE REPORT")
    lines.append("Samuel Carnochan | UFCFXK-30-3")
    lines.append("=" * 65)

    lines.append("\nTarget     : 2024-25 Premier League prediction")
    lines.append(f"Promoted   : {sorted(PROMOTED_TEAMS)}")
    lines.append(f"Cols kept  : {len(KEEP_COLS)} + Season tag = {len(KEEP_COLS)+1} per file")

    valid = [s for s in stats if "error" not in s]
    if valid:
        total_raw  = sum(s["raw_rows"]  for s in valid)
        total_kept = sum(s["rows_kept"] for s in valid)
        raw_cols   = valid[0]["raw_cols"]
        kept_cols  = valid[0]["cols_kept"]
        reduction  = 100 * (1 - kept_cols / raw_cols)

        lines.append("\n" + "─" * 65)
        lines.append("OVERALL SUMMARY")
        lines.append("─" * 65)
        lines.append(f"  Total raw rows         : {total_raw}")
        lines.append(f"  Total rows after sieve : {total_kept}")
        lines.append(f"  Rows removed           : {total_raw - total_kept}")
        lines.append(f"  Columns (raw)          : {raw_cols}")
        lines.append(f"  Columns (sieved)       : {kept_cols}")
        lines.append(f"  Column reduction       : {raw_cols} -> {kept_cols} "
                     f"({reduction:.0f}% reduction)")

    lines.append("\n" + "─" * 65)
    lines.append("FILE BREAKDOWN")
    lines.append("─" * 65)
    lines.append(f"\n  {'Key':<10} {'Season':<9} {'Div':<5} "
                 f"{'Raw':>7} {'Kept':>7}   Output")
    lines.append("  " + "-" * 60)
    for s in stats:
        if "error" in s:
            lines.append(f"  {s['key']:<10}  ERROR — {s['error']}")
            continue
        lines.append(
            f"  {s['key']:<10} {s['season']:<9} {s['div']:<5} "
            f"{s['raw_rows']:>7} {s['rows_kept']:>7}   {s['output']}"
        )
        lines.append(f"  {'':35}  {s['row_note']}")

    lines.append("\n" + "─" * 65)
    lines.append("COLUMNS KEPT IN EVERY SIEVED FILE")
    lines.append("─" * 65)
    for c in ["Season"] + KEEP_COLS:
        lines.append(f"  {c}")

    lines.append("\n" + "─" * 65)
    lines.append("NEXT STEP")
    lines.append("─" * 65)
    lines.append(
        "  Update SOURCE_FILES in data_pipeline.py to point at\n"
        "  'Sieved Data' instead of 'Large DataSets', then re-run\n"
        "  data_pipeline.py to rebuild the feature dataset."
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  Report saved -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run_sieve():
    print("=" * 65)
    print("DATA SIEVE")
    print("Samuel Carnochan | UFCFXK-30-3")
    print("=" * 65)
    print(f"\nSource : {DATA_DIR}")
    print(f"Output : {OUT_DIR}")
    print(f"\nChampionship rows kept for : {sorted(PROMOTED_TEAMS)}")
    print(f"Columns retained per file  : {len(KEEP_COLS)} + Season tag")

    stats = []
    for key, (filename, div, season) in SOURCE_FILES.items():
        result = sieve_file(key, filename, div, season)
        stats.append(result)

    write_report(stats)

    # Print final summary table
    print("\n" + "=" * 65)
    print("SIEVE COMPLETE")
    print("=" * 65)
    print(f"\n  {'Key':<10} {'Season':<9} {'Div':<5} {'Raw':>7} {'Kept':>7}")
    print("  " + "-" * 42)
    for s in stats:
        if "error" not in s:
            print(f"  {s['key']:<10} {s['season']:<9} {s['div']:<5} "
                  f"{s['raw_rows']:>7} {s['rows_kept']:>7}")

    print(f"\n  All sieved files written to:")
    print(f"  {OUT_DIR}")
    print(f"\n  Next: update SOURCE_FILES in data_pipeline.py to point")
    print(f"        at 'Sieved Data', then run data_pipeline.py")


if __name__ == "__main__":
    run_sieve()
