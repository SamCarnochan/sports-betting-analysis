"""
streamlit_dashboard.py
======================
Sports Betting Analysis - Interactive Dashboard
Samuel Carnochan | 21014495 | UFCFXK-30-3

Streamlit web application that visualises model predictions,
Expected Value analysis, and comparison with actual 2024-25
Premier League results.

USAGE
-----
  streamlit run streamlit_dashboard.py

INPUTS (read from Model Outputs/)
----------------------------------
  predictions_2425.csv    : all 380 fixture predictions + actuals
  positive_ev_2425.csv    : filtered positive-EV opportunities
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix

# ─────────────────────────────────────────────────────────
# 0. CONFIG & DATA LOADING
# ─────────────────────────────────────────────────────────

st.set_page_config(
    page_title="PL Betting Analysis — Samuel Carnochan",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

_script_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(_script_dir, "Model Outputs")


@st.cache_data
def load_data():
    """Load and prepare all data. Cached to avoid reloading on interaction."""
    df = pd.read_csv(os.path.join(MODEL_DIR, "predictions_2425.csv"))
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)
    df["correct"] = (df["rf_predicted"] == df["actual_FTR"]).astype(int)
    df["match_label"] = df["HomeTeam"] + " vs " + df["AwayTeam"]

    pos_ev = pd.read_csv(os.path.join(MODEL_DIR, "positive_ev_2425.csv"))
    pos_ev["Date"] = pd.to_datetime(pos_ev["Date"], dayfirst=True)
    pos_ev["ev_correct"] = pos_ev["best_ev_outcome"] == pos_ev["actual_FTR"]

    return df, pos_ev


df, pos_ev = load_data()
teams = sorted(df["HomeTeam"].unique())


# ─────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────

def build_league_table(dataframe, result_col, gh_col=None, ga_col=None):
    """Build a league table from a result column."""
    table = []
    for team in teams:
        hm = dataframe[dataframe["HomeTeam"] == team]
        am = dataframe[dataframe["AwayTeam"] == team]
        w = (hm[result_col] == "H").sum() + (am[result_col] == "A").sum()
        d = (hm[result_col] == "D").sum() + (am[result_col] == "D").sum()
        l = (hm[result_col] == "A").sum() + (am[result_col] == "H").sum()
        gf = (hm[gh_col].sum() + am[ga_col].sum()) if gh_col else 0
        ga = (hm[ga_col].sum() + am[gh_col].sum()) if ga_col else 0
        table.append({
            "Team": team, "W": w, "D": d, "L": l,
            "GF": int(gf), "GA": int(ga), "GD": int(gf - ga),
            "Pts": w * 3 + d
        })
    return pd.DataFrame(table).sort_values(
        ["Pts", "GD"], ascending=[False, False]
    ).reset_index(drop=True)


COLOURS = {
    "H": "#2ecc71",  # green
    "D": "#f39c12",  # amber
    "A": "#e74c3c",  # red
    "bg": "#0e1117",
    "card": "#1a1a2e",
    "accent": "#3498db",
}


# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────

st.sidebar.title("⚽ PL Betting Analysis")
st.sidebar.caption("Samuel Carnochan | 21014495")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["📊 Overview", "🔍 Match Explorer", "🏆 League Table",
     "💰 EV Analysis", "📈 Model Performance", "👕 Team Analysis"],
)

st.sidebar.divider()
st.sidebar.markdown(
    "**UFCFXK-30-3**  \n"
    "Digital Systems Project  \n"
    "2025-26"
)


# ═════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═════════════════════════════════════════════════════════

if page == "📊 Overview":
    st.title("2024-25 Premier League — Prediction Analysis")
    st.markdown(
        "Random Forest and XGBoost models trained on 2021-24 data, "
        "generating rolling predictions for all 380 fixtures."
    )

    # ── Key metrics row ───────────────────────────────────
    rf_acc = accuracy_score(df["actual_FTR"], df["rf_predicted"])
    xgb_acc = accuracy_score(df["actual_FTR"], df["xgb_predicted"])
    baseline = df["actual_FTR"].value_counts().max() / len(df)

    stake = 10.0
    returns = sum(
        stake * row[f"Avg{row['best_ev_outcome']}"]
        for _, row in pos_ev[pos_ev["ev_correct"]].iterrows()
    )
    profit = returns - len(pos_ev) * stake
    roi = profit / (len(pos_ev) * stake) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RF Accuracy", f"{rf_acc:.1%}", f"+{(rf_acc-baseline)*100:.1f}pp vs baseline")
    c2.metric("XGB Accuracy", f"{xgb_acc:.1%}")
    c3.metric("Positive EV Bets", f"{len(pos_ev)} / 380")
    c4.metric("EV Betting ROI", f"{roi:+.1f}%", f"£{profit:+,.0f} profit")

    st.divider()

    # ── Two-column charts ─────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Result Distribution")
        actual_d = df["actual_FTR"].value_counts()
        pred_d = df["rf_predicted"].value_counts()
        fig = go.Figure(data=[
            go.Bar(name="Actual", x=["Home", "Draw", "Away"],
                   y=[actual_d.get("H", 0), actual_d.get("D", 0), actual_d.get("A", 0)],
                   marker_color=[COLOURS["H"], COLOURS["D"], COLOURS["A"]]),
            go.Bar(name="Predicted", x=["Home", "Draw", "Away"],
                   y=[pred_d.get("H", 0), pred_d.get("D", 0), pred_d.get("A", 0)],
                   marker_color=[COLOURS["H"], COLOURS["D"], COLOURS["A"]],
                   opacity=0.5),
        ])
        fig.update_layout(barmode="group", height=350, margin=dict(t=10, b=30))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Monthly Accuracy")
        df["month"] = df["Date"].dt.to_period("M").astype(str)
        monthly = df.groupby("month").agg(
            acc=("correct", "mean"), n=("correct", "count")
        ).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly["month"], y=monthly["acc"],
            mode="lines+markers", name="Accuracy",
            line=dict(color=COLOURS["accent"], width=2),
            marker=dict(size=8),
        ))
        fig.add_hline(y=rf_acc, line_dash="dash", line_color="grey",
                      annotation_text=f"Season avg ({rf_acc:.1%})")
        fig.update_layout(
            yaxis_tickformat=".0%", height=350,
            margin=dict(t=10, b=30), yaxis_range=[0.3, 0.75],
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Confidence calibration ────────────────────────────
    st.subheader("Confidence vs Accuracy")
    st.caption("When the model is more confident, is it actually more accurate?")

    bands = [(0.0, 0.40, "<40%"), (0.40, 0.50, "40-50%"),
             (0.50, 0.60, "50-60%"), (0.60, 0.70, "60-70%"),
             (0.70, 1.01, "70%+")]
    band_data = []
    for lo, hi, label in bands:
        mask = (df["rf_confidence"] >= lo) & (df["rf_confidence"] < hi)
        subset = df[mask]
        if len(subset) > 0:
            band_data.append({
                "band": label, "accuracy": subset["correct"].mean(),
                "count": len(subset)
            })

    if band_data:
        bdf = pd.DataFrame(band_data)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=bdf["band"], y=bdf["accuracy"],
            marker_color=COLOURS["accent"],
            text=[f"{a:.0%}<br>n={n}" for a, n in zip(bdf["accuracy"], bdf["count"])],
            textposition="outside",
        ))
        fig.add_hline(y=rf_acc, line_dash="dash", line_color="grey")
        fig.update_layout(
            yaxis_tickformat=".0%", height=350,
            margin=dict(t=10, b=30), yaxis_range=[0, 1],
            xaxis_title="Model Confidence Band",
            yaxis_title="Actual Accuracy",
        )
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════
# PAGE: MATCH EXPLORER
# ═════════════════════════════════════════════════════════

elif page == "🔍 Match Explorer":
    st.title("Match Explorer")

    # ── Filters ───────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        team_filter = st.selectbox("Filter by team", ["All Teams"] + teams)
    with col2:
        result_filter = st.selectbox(
            "Filter by prediction result",
            ["All", "Correct Only", "Incorrect Only"]
        )
    with col3:
        outcome_filter = st.selectbox(
            "Filter by predicted outcome",
            ["All", "Home Win", "Draw", "Away Win"]
        )

    filtered = df.copy()
    if team_filter != "All Teams":
        filtered = filtered[
            (filtered["HomeTeam"] == team_filter) |
            (filtered["AwayTeam"] == team_filter)
        ]
    if result_filter == "Correct Only":
        filtered = filtered[filtered["correct"] == 1]
    elif result_filter == "Incorrect Only":
        filtered = filtered[filtered["correct"] == 0]
    if outcome_filter == "Home Win":
        filtered = filtered[filtered["rf_predicted"] == "H"]
    elif outcome_filter == "Draw":
        filtered = filtered[filtered["rf_predicted"] == "D"]
    elif outcome_filter == "Away Win":
        filtered = filtered[filtered["rf_predicted"] == "A"]

    st.caption(f"Showing {len(filtered)} of 380 fixtures")

    # ── Display table ─────────────────────────────────────
    display_cols = [
        "Date", "HomeTeam", "AwayTeam",
        "rf_predicted", "rf_confidence", "actual_FTR",
        "rf_prob_H", "rf_prob_D", "rf_prob_A",
        "best_ev_outcome", "best_ev_avg",
    ]
    display = filtered[display_cols].copy()
    display["Date"] = display["Date"].dt.strftime("%d/%m/%Y")
    display.columns = [
        "Date", "Home", "Away", "Predicted", "Confidence", "Actual",
        "P(H)", "P(D)", "P(A)", "Best EV", "EV Value",
    ]

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=500,
        column_config={
            "Confidence": st.column_config.ProgressColumn(
                format="%.1%%", min_value=0, max_value=1
            ),
            "P(H)": st.column_config.NumberColumn(format="%.1%%"),
            "P(D)": st.column_config.NumberColumn(format="%.1%%"),
            "P(A)": st.column_config.NumberColumn(format="%.1%%"),
            "EV Value": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    # ── Selected match detail ─────────────────────────────
    st.divider()
    st.subheader("Match Detail")
    match_options = filtered["match_label"] + " (" + filtered["Date"].dt.strftime("%d/%m") + ")"
    selected = st.selectbox("Select a fixture", match_options.values)

    if selected:
        idx = match_options[match_options == selected].index[0]
        row = df.loc[idx]

        c1, c2, c3 = st.columns([1, 2, 1])

        with c1:
            st.markdown(f"### 🏠 {row['HomeTeam']}")
            st.metric("ELO Rating", f"{row['home_elo_pre']:.0f}")
            st.metric("Actual Goals", f"{int(row['actual_FTHG'])}")

        with c2:
            fig = go.Figure(data=[go.Bar(
                x=["Home", "Draw", "Away"],
                y=[row["rf_prob_H"], row["rf_prob_D"], row["rf_prob_A"]],
                marker_color=[COLOURS["H"], COLOURS["D"], COLOURS["A"]],
                text=[f"{row['rf_prob_H']:.1%}", f"{row['rf_prob_D']:.1%}", f"{row['rf_prob_A']:.1%}"],
                textposition="outside",
            )])
            fig.update_layout(
                title="RF Probability Distribution",
                yaxis_tickformat=".0%", height=300,
                margin=dict(t=40, b=20), yaxis_range=[0, 1],
            )
            st.plotly_chart(fig, use_container_width=True)

            correct = "✅ Correct" if row["rf_predicted"] == row["actual_FTR"] else "❌ Incorrect"
            st.markdown(
                f"**Predicted: {row['rf_predicted']}** | "
                f"**Actual: {row['actual_FTR']}** | {correct}"
            )

        with c3:
            st.markdown(f"### ✈️ {row['AwayTeam']}")
            st.metric("ELO Rating", f"{row['away_elo_pre']:.0f}")
            st.metric("Actual Goals", f"{int(row['actual_FTAG'])}")


# ═════════════════════════════════════════════════════════
# PAGE: LEAGUE TABLE
# ═════════════════════════════════════════════════════════

elif page == "🏆 League Table":
    st.title("Predicted vs Actual League Table")

    pred_table = build_league_table(df, "rf_predicted")
    actual_table = build_league_table(df, "actual_FTR", "actual_FTHG", "actual_FTAG")

    actual_pos = {row["Team"]: i + 1 for i, row in actual_table.iterrows()}
    pred_pos = {row["Team"]: i + 1 for i, row in pred_table.iterrows()}

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Predicted Table")
        pred_display = pred_table.copy()
        pred_display.index = range(1, 21)
        pred_display.index.name = "Pos"
        st.dataframe(pred_display[["Team", "W", "D", "L", "Pts"]], height=740)

    with col2:
        st.subheader("Actual Table")
        actual_display = actual_table.copy()
        actual_display.index = range(1, 21)
        actual_display.index.name = "Pos"
        st.dataframe(actual_display[["Team", "W", "D", "L", "GF", "GA", "GD", "Pts"]], height=740)

    # ── Position comparison chart ─────────────────────────
    st.divider()
    st.subheader("Position Comparison")

    comparison = []
    for team in teams:
        comparison.append({
            "Team": team,
            "Predicted": pred_pos[team],
            "Actual": actual_pos[team],
            "Diff": pred_pos[team] - actual_pos[team],
        })
    comp_df = pd.DataFrame(comparison).sort_values("Actual")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=comp_df["Actual"], y=comp_df["Predicted"],
        mode="markers+text", text=comp_df["Team"],
        textposition="top center", textfont=dict(size=10),
        marker=dict(size=12, color=COLOURS["accent"]),
    ))
    fig.add_trace(go.Scatter(
        x=[1, 20], y=[1, 20], mode="lines",
        line=dict(dash="dash", color="grey"),
        name="Perfect prediction",
    ))
    fig.update_layout(
        xaxis_title="Actual Position", yaxis_title="Predicted Position",
        height=500, xaxis=dict(range=[0, 21], dtick=1),
        yaxis=dict(range=[0, 21], dtick=1, autorange="reversed"),
        xaxis_autorange="reversed",
        showlegend=False, margin=dict(t=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    from scipy.stats import spearmanr
    corr, pval = spearmanr(
        [pred_pos[t] for t in teams],
        [actual_pos[t] for t in teams]
    )
    mae_pos = np.mean([abs(pred_pos[t] - actual_pos[t]) for t in teams])
    c1, c2 = st.columns(2)
    c1.metric("Spearman Correlation", f"{corr:.4f}")
    c2.metric("Mean Position Error", f"{mae_pos:.1f} places")


# ═════════════════════════════════════════════════════════
# PAGE: EV ANALYSIS
# ═════════════════════════════════════════════════════════

elif page == "💰 EV Analysis":
    st.title("Expected Value Analysis")
    st.markdown(
        "**EV = (Model Probability × Bookmaker Decimal Odds) − 1**  \n"
        "Positive EV indicates the model believes the true probability "
        "exceeds the bookmaker's implied probability."
    )

    # ── Summary metrics ───────────────────────────────────
    stake = 10.0
    returns = sum(
        stake * row[f"Avg{row['best_ev_outcome']}"]
        for _, row in pos_ev[pos_ev["ev_correct"]].iterrows()
    )
    total_staked = len(pos_ev) * stake
    profit = returns - total_staked

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("EV Bets Identified", f"{len(pos_ev)}")
    c2.metric("Hit Rate", f"{pos_ev['ev_correct'].mean():.1%}")
    c3.metric("Total Profit", f"£{profit:+,.2f}")
    c4.metric("ROI", f"{profit/total_staked*100:+.1f}%")

    st.divider()

    # ── EV by outcome ────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("EV Bets by Outcome")
        ev_by_out = []
        for o, label in [("H", "Home"), ("D", "Draw"), ("A", "Away")]:
            subset = pos_ev[pos_ev["best_ev_outcome"] == o]
            if len(subset) > 0:
                hit = subset["ev_correct"].sum()
                ev_by_out.append({
                    "Outcome": label, "Bets": len(subset),
                    "Won": int(hit), "Hit Rate": hit / len(subset),
                })
        ev_out_df = pd.DataFrame(ev_by_out)
        st.dataframe(ev_out_df, hide_index=True, use_container_width=True)

    with col2:
        st.subheader("EV Distribution")
        fig = go.Figure(data=[go.Histogram(
            x=pos_ev["best_ev_avg"], nbinsx=30,
            marker_color=COLOURS["accent"],
        )])
        fig.update_layout(
            xaxis_title="Expected Value",
            yaxis_title="Frequency",
            height=300, margin=dict(t=10, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Cumulative profit chart ───────────────────────────
    st.subheader("Cumulative Profit (flat £10 stakes)")
    pos_ev_sorted = pos_ev.sort_values("Date").reset_index(drop=True)
    cumulative = []
    running = 0.0
    for _, row in pos_ev_sorted.iterrows():
        outcome = row["best_ev_outcome"]
        if outcome == row["actual_FTR"]:
            running += stake * row[f"Avg{outcome}"] - stake
        else:
            running -= stake
        cumulative.append(running)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pos_ev_sorted["Date"], y=cumulative,
        mode="lines", fill="tozeroy",
        line=dict(color=COLOURS["accent"], width=2),
        fillcolor="rgba(52, 152, 219, 0.2)",
    ))
    fig.add_hline(y=0, line_color="grey", line_dash="dash")
    fig.update_layout(
        yaxis_title="Cumulative Profit (£)",
        height=400, margin=dict(t=10, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Top EV bets table ─────────────────────────────────
    st.subheader("Top 20 EV Opportunities")
    top_ev = pos_ev.nlargest(20, "best_ev_avg")
    display_ev = top_ev[[
        "Date", "HomeTeam", "AwayTeam", "rf_predicted", "rf_confidence",
        "best_ev_outcome", "best_ev_avg", "actual_FTR"
    ]].copy()
    display_ev["Date"] = display_ev["Date"].dt.strftime("%d/%m/%Y")
    display_ev["Result"] = np.where(
        display_ev["best_ev_outcome"] == display_ev["actual_FTR"], "✅", "❌"
    )
    display_ev.columns = [
        "Date", "Home", "Away", "Predicted", "Confidence",
        "EV Outcome", "EV Value", "Actual", "Result"
    ]
    st.dataframe(display_ev, hide_index=True, use_container_width=True)


# ═════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════

elif page == "📈 Model Performance":
    st.title("Model Performance")

    rf_acc = accuracy_score(df["actual_FTR"], df["rf_predicted"])
    xgb_acc = accuracy_score(df["actual_FTR"], df["xgb_predicted"])

    # ── Confusion matrix ──────────────────────────────────
    st.subheader("Confusion Matrix (Random Forest)")
    labels = ["H", "D", "A"]
    cm = confusion_matrix(df["actual_FTR"], df["rf_predicted"], labels=labels)

    fig = go.Figure(data=go.Heatmap(
        z=cm, x=["Pred H", "Pred D", "Pred A"],
        y=["Actual H", "Actual D", "Actual A"],
        text=cm, texttemplate="%{text}",
        colorscale="Blues", showscale=False,
    ))
    fig.update_layout(height=400, margin=dict(t=10, b=30))
    st.plotly_chart(fig, use_container_width=True)

    # ── Per-class metrics ─────────────────────────────────
    st.subheader("Per-Class Performance")
    class_data = []
    for i, (label, name) in enumerate(zip(labels, ["Home Win", "Draw", "Away Win"])):
        tp = cm[i][i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        class_data.append({
            "Outcome": name, "Precision": f"{prec:.1%}",
            "Recall": f"{rec:.1%}", "F1-Score": f"{f1:.3f}",
            "Support": int(cm[i, :].sum()),
        })
    st.dataframe(pd.DataFrame(class_data), hide_index=True, use_container_width=True)

    st.divider()

    # ── RF vs XGB ─────────────────────────────────────────
    st.subheader("Random Forest vs XGBoost")

    col1, col2 = st.columns(2)
    with col1:
        agree = (df["rf_predicted"] == df["xgb_predicted"]).mean()
        st.metric("Agreement Rate", f"{agree:.1%}")
        st.metric("RF Accuracy", f"{rf_acc:.1%}")
        st.metric("XGB Accuracy", f"{xgb_acc:.1%}")

    with col2:
        disagree = df[df["rf_predicted"] != df["xgb_predicted"]]
        rf_right = (disagree["rf_predicted"] == disagree["actual_FTR"]).sum()
        xgb_right = (disagree["xgb_predicted"] == disagree["actual_FTR"]).sum()
        neither = len(disagree) - rf_right - xgb_right

        fig = go.Figure(data=[go.Pie(
            labels=["RF Correct", "XGB Correct", "Neither"],
            values=[rf_right, xgb_right, neither],
            marker=dict(colors=[COLOURS["H"], COLOURS["A"], "#95a5a6"]),
            hole=0.4,
        )])
        fig.update_layout(
            title=f"When Models Disagree ({len(disagree)} fixtures)",
            height=350, margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Probability calibration ───────────────────────────
    st.subheader("Probability Calibration (Home Win)")
    st.caption("Does a predicted 60% probability actually mean ~60% of the time?")

    prob_bins = [(0.0, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5),
                 (0.5, 0.6), (0.6, 0.7), (0.7, 1.01)]
    cal_data = []
    for lo, hi in prob_bins:
        mask = (df["rf_prob_H"] >= lo) & (df["rf_prob_H"] < hi)
        subset = df[mask]
        if len(subset) > 5:
            cal_data.append({
                "bin": f"{lo:.0%}-{hi:.0%}",
                "mean_pred": subset["rf_prob_H"].mean(),
                "actual_rate": (subset["actual_FTR"] == "H").mean(),
                "count": len(subset),
            })

    if cal_data:
        cal_df = pd.DataFrame(cal_data)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=cal_df["mean_pred"], y=cal_df["actual_rate"],
            mode="markers+lines", name="Model",
            marker=dict(size=12, color=COLOURS["accent"]),
            text=[f"n={n}" for n in cal_df["count"]],
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="grey"),
            name="Perfect calibration",
        ))
        fig.update_layout(
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Actual Frequency",
            height=400, margin=dict(t=10, b=30),
            xaxis=dict(range=[0, 0.85]),
            yaxis=dict(range=[0, 0.85]),
        )
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════
# PAGE: TEAM ANALYSIS
# ═════════════════════════════════════════════════════════

elif page == "👕 Team Analysis":
    st.title("Team Analysis")

    selected_team = st.selectbox("Select a team", teams)

    team_matches = df[
        (df["HomeTeam"] == selected_team) |
        (df["AwayTeam"] == selected_team)
    ].copy()

    team_acc = team_matches["correct"].mean()
    team_home = team_matches[team_matches["HomeTeam"] == selected_team]
    team_away = team_matches[team_matches["AwayTeam"] == selected_team]

    # ── Team metrics ──────────────────────────────────────
    actual_table = build_league_table(df, "actual_FTR", "actual_FTHG", "actual_FTAG")
    pred_table = build_league_table(df, "rf_predicted")
    act_row = actual_table[actual_table["Team"] == selected_team].iloc[0]
    pred_row = pred_table[pred_table["Team"] == selected_team].iloc[0]
    act_pos = actual_table[actual_table["Team"] == selected_team].index[0] + 1
    pred_pos_val = pred_table[pred_table["Team"] == selected_team].index[0] + 1

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Prediction Accuracy", f"{team_acc:.1%}")
    c2.metric("Actual Points", f"{act_row['Pts']} (pos {act_pos})")
    c3.metric("Predicted Points", f"{pred_row['Pts']} (pos {pred_pos_val})")
    c4.metric("Position Error", f"{abs(act_pos - pred_pos_val)} places")

    st.divider()

    # ── Match-by-match timeline ───────────────────────────
    st.subheader(f"{selected_team} — Match Results Timeline")

    team_matches = team_matches.sort_values("Date")
    results_timeline = []
    cum_correct = 0
    for i, (_, row) in enumerate(team_matches.iterrows(), 1):
        is_home = row["HomeTeam"] == selected_team
        opponent = row["AwayTeam"] if is_home else row["HomeTeam"]
        venue = "H" if is_home else "A"
        cum_correct += row["correct"]
        results_timeline.append({
            "Match": i,
            "Date": row["Date"],
            "Opponent": f"{'vs' if is_home else '@'} {opponent}",
            "Predicted": row["rf_predicted"],
            "Actual": row["actual_FTR"],
            "Correct": "✅" if row["correct"] else "❌",
            "Confidence": row["rf_confidence"],
            "Running Acc": cum_correct / i,
        })

    timeline_df = pd.DataFrame(results_timeline)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timeline_df["Match"], y=timeline_df["Running Acc"],
        mode="lines+markers", name="Running Accuracy",
        line=dict(color=COLOURS["accent"], width=2),
        marker=dict(
            size=8,
            color=[COLOURS["H"] if c == "✅" else COLOURS["A"]
                   for c in timeline_df["Correct"]],
        ),
        text=timeline_df["Opponent"],
        hovertemplate="Match %{x}<br>%{text}<br>Accuracy: %{y:.1%}",
    ))
    fig.add_hline(y=rf_acc, line_dash="dash", line_color="grey",
                  annotation_text="Season average")
    fig.update_layout(
        yaxis_tickformat=".0%", height=350,
        margin=dict(t=10, b=30),
        xaxis_title="Match Number", yaxis_title="Running Accuracy",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Match detail table ────────────────────────────────
    display_timeline = timeline_df[[
        "Date", "Opponent", "Predicted", "Actual", "Correct", "Confidence"
    ]].copy()
    display_timeline["Date"] = display_timeline["Date"].dt.strftime("%d/%m/%Y")
    st.dataframe(display_timeline, hide_index=True, use_container_width=True, height=400)
