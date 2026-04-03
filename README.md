# Sports Betting Analysis to Support Betting Odds and Statistics

**Samuel Carnochan — 21014495**  
**UFCFXK-30-3 Digital Systems Project**  
**University of the West of England, Bristol**  
**Supervisor: Desmond Case**

---

## Overview

This project develops a football analytics platform that applies machine learning to historical English Premier League and Championship data to predict match outcomes and identify **Expected Value (EV)** opportunities — moments where bookmaker odds are statistically mispriced relative to model-derived probabilities.

The system consists of a four-stage Python pipeline feeding into a **Streamlit dashboard**, combining a structured MySQL database, **Random Forest** and **XGBoost** ensemble classifiers, ELO rating tracking, and rolling team form metrics.

The prediction target is the **2024-25 Premier League season**. Models are trained exclusively on 2021-22, 2022-23, and 2023-24 data. The 2024-25 season is never seen during training — all 380 fixtures are predicted blind in chronological order.

---

## Repository Structure

```
sports-betting-analysis/
│
├── Large DataSets/                     # Raw source CSVs from football-data.co.uk
│   ├── PremierLeague-2122.csv
│   ├── PremierLeague-2223.csv
│   ├── PremierLeague-2324.csv
│   ├── PremierLeague-2425.csv
│   ├── Championship-2122.csv
│   ├── Championship-2223.csv
│   ├── Championship-2324.csv
│   └── Key.txt                         # Column reference guide
│
├── Sieved Data/                        # Filtered CSVs (31 cols, promoted teams only for Champ.)
│   ├── PremierLeague-2122-sieved.csv
│   ├── PremierLeague-2223-sieved.csv
│   ├── PremierLeague-2324-sieved.csv
│   ├── PremierLeague-2425-sieved.csv
│   ├── Championship-2122-sieved.csv    # 0 rows — Ipswich in League One, others in PL
│   ├── Championship-2223-sieved.csv    # 0 rows — same reason
│   ├── Championship-2324-sieved.csv    # 132 rows — Ipswich, Leicester, Southampton
│   └── sieve_report.txt
│
├── Cleaned Data/                       # Pipeline outputs
│   ├── cleaned_matches.csv             # Merged and cleaned match data
│   └── featured_matches.csv           # Full feature-engineered training dataset
│
├── Model Outputs/                      # Trained models, predictions, reports
│   ├── rf_model.pkl                    # Trained Random Forest (regenerate if missing)
│   ├── xgb_model.pkl                   # Trained XGBoost
│   ├── label_encoder.pkl
│   ├── feature_cols.pkl
│   ├── feature_importance.csv
│   ├── model_report.txt
│   ├── predictions_2425.csv            # All 380 2024-25 predictions with EV
│   ├── positive_ev_2425.csv            # Filtered positive-EV opportunities (205 fixtures)
│   ├── season_summary_2425.txt         # Human-readable season report
│   └── comparison_report_2425.txt      # Predictions vs actual results
│
├── data_sieve.py                       # Stage 1 — column/row reduction of raw CSVs
├── data_pipeline.py                    # Stage 2 — cleaning, ELO, feature engineering
├── model_training.py                   # Stage 3 — RF and XGBoost training + CV
├── predict_2425.py                     # Stage 4 — rolling blind predictions for 2024-25
├── comparison_analysis.py              # Post-season comparison of predictions vs actuals
├── streamlit_dashboard.py              # Interactive Streamlit frontend
├── pipeline_report.txt                 # Data quality and summary report
└── .gitignore
```

> **Note:** `.pkl` model files are excluded from version control by `.gitignore`. Run `model_training.py` to regenerate them. See *Running the Pipeline* below.

---

## Pipeline

The project runs as a sequential four-stage pipeline. Each script must be run in order on a first setup.

```
data_sieve.py  →  data_pipeline.py  →  model_training.py  →  predict_2425.py
```

### Stage 1 — `data_sieve.py`

Reduces the seven raw CSVs from 106 columns down to 31, and filters Championship data to retain only matches involving the three teams promoted to the 2024-25 Premier League: **Ipswich**, **Leicester**, and **Southampton**.

- **Why:** The raw files contain ~76 redundant bookmaker columns (alternative odds providers, Asian handicap lines, over/under lines). Only Bet365, market average, and market maximum odds are retained alongside core match and performance data.
- **Why Championship at all:** The promoted teams had no Premier League ELO or form history going into 2024-25. Retaining their Championship 2023-24 fixtures gives the model a starting point for those teams.
- **Output:** `Sieved Data/*.csv`

### Stage 2 — `data_pipeline.py`

Loads all sieved CSVs, merges them, cleans the data, and engineers the full feature set used for training.

**Feature engineering includes:**
- **ELO ratings** — updated after every match using K=32, home advantage offset of 100 points. Ratings persist across seasons so Championship form carries into Premier League predictions.
- **Rolling form** — 5-game window for points per game, goals scored/conceded, shots on target, and win/loss streaks. Computed prospectively (only past matches used) to prevent data leakage.
- **Season home/away splits** — separate cumulative PPG tracked for home and away performance within each season.
- **Implied probabilities** — derived from market average odds and margin-normalised to sum to 1.0.
- **Encoded team identities** — label-encoded home and away team integers for tree-based models.

All features are calculated using only data available *before* each match, eliminating leakage.

- **Output:** `Cleaned Data/cleaned_matches.csv`, `Cleaned Data/featured_matches.csv`, `pipeline_report.txt`

### Stage 3 — `model_training.py`

Trains **Random Forest** and **XGBoost** classifiers on the 2021-22, 2022-23, and 2023-24 training seasons.

**Model configuration:**
| Parameter | Random Forest | XGBoost |
|---|---|---|
| Estimators | 500 | 300 |
| Max depth | 12 | 5 |
| Learning rate | — | 0.05 |
| Class weighting | Balanced | — |
| OOB score | Yes | — |

**Evaluation:** 5-fold stratified cross-validation is the primary reported metric (~54–55% accuracy), consistent with published literature on Premier League prediction (Baboota and Kaur, 2019). In-sample accuracy is not reported as it reflects memorisation rather than predictive power.

- **Output:** `Model Outputs/rf_model.pkl`, `xgb_model.pkl`, `label_encoder.pkl`, `feature_cols.pkl`, `feature_importance.csv`, `model_report.txt`

### Stage 4 — `predict_2425.py`

Generates **blind rolling predictions** for all 380 2024-25 Premier League fixtures.

The model has never seen 2024-25 data. Predictions are made chronologically — each prediction feeds ELO and form updates for the next fixture, meaning errors compound forward as they would in a real pre-season forecasting scenario. **Actual results are stored in the output CSV for later comparison only and are never read during the prediction loop.**

**Promoted team adjustment:** Ipswich, Leicester, and Southampton each receive a flat **−100 ELO deduction** before the season begins, reflecting their consistent underperformance against Premier League opposition after promotion.

**Expected Value (EV):**

```
EV = (Model Probability × Bookmaker Decimal Odds) − 1
```

A positive EV indicates the model considers an outcome more likely than the bookmaker's implied probability. The positive EV filter requires EV > 0.05 and model confidence ≥ 0.45.

- **Output:** `predictions_2425.csv` (380 fixtures), `positive_ev_2425.csv` (filtered bets), `season_summary_2425.txt`

---

## Key Results (2024-25 Season)

| Metric | Value |
|---|---|
| Total fixtures predicted | 380 |
| Positive EV opportunities | 205 / 380 (53.9%) |
| Mean EV on flagged bets | 0.4666 |
| Max EV (Liverpool vs Leicester, 26/12/2024) | 2.1959 |
| Mean model confidence | 0.5019 |
| High confidence fixtures (>0.60) | 78 |

**Predicted top 3:**

| Pos | Team | W | D | L | Pts |
|---|---|---|---|---|---|
| 1 | Arsenal | 33 | 4 | 1 | 103 |
| 2 | Man City | 33 | 4 | 1 | 103 |
| 3 | Liverpool | 32 | 4 | 2 | 100 |

**Predicted relegation:**

| Pos | Team | Pts | Note |
|---|---|---|---|
| 18 | Ipswich | 15 | Promoted |
| 19 | Leicester | 6 | Promoted |
| 20 | Southampton | 2 | Promoted |

---

## Installation and Setup

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost joblib streamlit
```

Or using a requirements file if provided:

```bash
pip install -r requirements.txt
```

### Running the pipeline (first time)

Run each script in order from the `DataSets/` root directory:

```bash
python data_sieve.py
python data_pipeline.py
python model_training.py
python predict_2425.py
```

### Running the dashboard

```bash
streamlit run streamlit_dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`.

---

## Data Source

All raw match data is sourced from:

> **football-data.co.uk** — https://www.football-data.co.uk/englandm.php

This is a publicly available repository of historical English football results, statistics, and bookmaker odds. A full column reference is available in `Large DataSets/Key.txt`.

**Seasons used:**

| File | Division | Rows | Role |
|---|---|---|---|
| PremierLeague-2122 | E0 | 380 | Training |
| PremierLeague-2223 | E0 | 380 | Training |
| PremierLeague-2324 | E0 | 380 | Training |
| Championship-2324 | E1 | 132 (sieved) | Promoted team history |
| PremierLeague-2425 | E0 | 380 | Prediction target |

---

## Feature Set (26 features)

| Feature | Description |
|---|---|
| `home_elo_pre` / `away_elo_pre` | ELO rating before the match |
| `elo_diff` | Home ELO minus Away ELO |
| `h_form_ppg` / `a_form_ppg` | Points per game over last 5 matches |
| `h_form_gscored` / `a_form_gscored` | Goals scored per game (last 5) |
| `h_form_gconceded` / `a_form_gconceded` | Goals conceded per game (last 5) |
| `h_form_sot` / `a_form_sot` | Shots on target per game (last 5) |
| `h_form_streak` / `a_form_streak` | Win/loss streak (positive=wins) |
| `home_season_ppg` / `away_season_ppg` | Cumulative home/away PPG this season |
| `home_away_ppg_diff` | Difference between home and away season PPG |
| `home_team_enc` / `away_team_enc` | Label-encoded team identifiers |
| `div_enc` | Division flag (0=PL, 1=Championship) |
| `implied_H` / `implied_D` / `implied_A` | Margin-normalised bookmaker implied probabilities |
| `*_diff` columns | Differential versions of paired features |

---

## Acknowledged Limitations

- **Rolling goal/SoT proxies:** Form updates during `predict_2425.py` use rolling averages for goals and shots on target because actual match stats are unknown before a fixture is played.
- **Error compounding:** Each prediction feeds ELO and form state for the next match, so early prediction errors propagate forward through the season.
- **Training window:** Three seasons of training data is a relatively small dataset for ensemble methods. Championship data is used only for the three promoted teams.
- **No injury or squad data:** The model operates on historical form and odds only. Player availability is not modelled.

---

## Ethical Statement

This tool is designed as an **analytical aid** to support informed decision-making and academic study of market efficiency. It is not intended as a commercial gambling recommendation engine. Responsible gambling principles are observed throughout and the tool complies with academic data integrity standards set by the University of the West of England.

---

## Academic Context

Key references underpinning the methodology:

- Baboota, R. and Kaur, H. (2019) Predictive analysis and modelling football results using machine learning approach for English Premier League. *International Journal of Forecasting*, 35(2), pp. 741–755.
- Dixon, M.J. and Coles, S.G. (1997) Modelling Association Football Scores and Efficiencies for Online Betting. *Journal of the Royal Statistical Society*, 46(1), pp. 265–282.
- Hvattum, L.M. and Arntzen, H. (2010) Using ELO ratings for match result prediction in association football. *International Journal of Forecasting*, 26(3), pp. 460–470.
- Angelini, G. and De Angelis, L. (2019) Efficiency of online football betting markets. *International Journal of Forecasting*, 35(2), pp. 712–721.
- Tax, N. and Joustra, Y. (2015) Predicting the Dutch football competition using public data: A machine learning approach. *Transactions on Machine Learning and Data Mining*, 8(1), pp. 21–36.
