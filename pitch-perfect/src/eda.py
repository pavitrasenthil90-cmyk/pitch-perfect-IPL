"""
eda.py
------
Generates all EDA visualisations for the Pitch Perfect project.
Charts are saved to the outputs/ directory.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

matplotlib.use("Agg")  # Non-interactive backend (safe for scripts)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = "Blues_r"
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)


def _save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✔ Saved: outputs/{name}")


# ─────────────────────────────────────────────
# 1. Team Win Percentage Bar Chart
# ─────────────────────────────────────────────
def plot_team_win_percentage(matches: pd.DataFrame) -> None:
    wins = matches["winner"].value_counts()
    total = pd.concat([matches["team1"], matches["team2"]]).value_counts()
    win_pct = (wins / total * 100).dropna().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(win_pct.index, win_pct.values, color=sns.color_palette("Blues_r", len(win_pct)))
    ax.set_title("Team Win Percentage — All-Time IPL (2008–2023)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Win %")
    ax.set_xlabel("Team")
    ax.tick_params(axis="x", rotation=45)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.1f}%",
            ha="center", va="bottom", fontsize=8,
        )
    _save(fig, "01_team_win_percentage.png")


# ─────────────────────────────────────────────
# 2. Top 10 Run Scorers (All-Time)
# ─────────────────────────────────────────────
def plot_top_batsmen(deliveries: pd.DataFrame) -> None:
    col = "batsman" if "batsman" in deliveries.columns else "batter"
    top = (
        deliveries.groupby(col)["batsman_runs"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(top.index, top.values, color=sns.color_palette("viridis", 10))
    ax.set_title("Top 10 IPL Run Scorers — All-Time", fontsize=14, fontweight="bold")
    ax.set_ylabel("Total Runs")
    ax.set_xlabel("Batsman")
    ax.tick_params(axis="x", rotation=45)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 30,
            f"{int(bar.get_height()):,}",
            ha="center", va="bottom", fontsize=8,
        )
    _save(fig, "02_top_batsmen.png")


# ─────────────────────────────────────────────
# 3. Top 10 Wicket Takers (All-Time)
# ─────────────────────────────────────────────
def plot_top_bowlers(deliveries: pd.DataFrame) -> None:
    wickets = deliveries[deliveries["is_wicket"] == 1]
    top = wickets["bowler"].value_counts().head(10)

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(top.index, top.values, color=sns.color_palette("rocket_r", 10))
    ax.set_title("Top 10 IPL Wicket Takers — All-Time", fontsize=14, fontweight="bold")
    ax.set_ylabel("Wickets")
    ax.set_xlabel("Bowler")
    ax.tick_params(axis="x", rotation=45)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            str(int(bar.get_height())),
            ha="center", va="bottom", fontsize=8,
        )
    _save(fig, "03_top_bowlers.png")


# ─────────────────────────────────────────────
# 4. Toss Decision Pie Chart
# ─────────────────────────────────────────────
def plot_toss_decision(matches: pd.DataFrame) -> None:
    counts = matches["toss_decision"].value_counts()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(
        counts.values,
        labels=counts.index.str.capitalize(),
        autopct="%1.1f%%",
        startangle=140,
        colors=["#4C72B0", "#DD8452"],
        wedgeprops={"edgecolor": "white"},
    )
    ax.set_title("Toss Decision Distribution", fontsize=14, fontweight="bold")
    _save(fig, "04_toss_decision.png")


# ─────────────────────────────────────────────
# 5. Toss Winner vs Match Winner
# ─────────────────────────────────────────────
def plot_toss_vs_win(matches: pd.DataFrame) -> None:
    toss_won_match = (matches["toss_winner"] == matches["winner"]).sum()
    toss_lost_match = len(matches) - toss_won_match

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(
        [toss_won_match, toss_lost_match],
        labels=["Won Toss & Match", "Won Toss, Lost Match"],
        autopct="%1.1f%%",
        colors=["#55A868", "#C44E52"],
        wedgeprops={"edgecolor": "white"},
        startangle=90,
    )
    ax.set_title("Toss Winner vs Match Winner", fontsize=14, fontweight="bold")
    _save(fig, "05_toss_vs_win.png")


# ─────────────────────────────────────────────
# 6. Over-by-Over Run Rate
# ─────────────────────────────────────────────
def plot_over_run_rate(deliveries: pd.DataFrame) -> None:
    over_col = "over" if "over" in deliveries.columns else None
    if over_col is None:
        print("  ⚠ 'over' column not found, skipping over-run-rate chart.")
        return

    avg_per_over = (
        deliveries[deliveries["inning"] == 1]
        .groupby(over_col)["total_runs"]
        .mean()
        .reset_index()
    )
    avg_per_over.columns = ["over", "avg_runs"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(avg_per_over["over"] + 1, avg_per_over["avg_runs"], marker="o", linewidth=2, color="#4C72B0")
    ax.fill_between(avg_per_over["over"] + 1, avg_per_over["avg_runs"], alpha=0.2, color="#4C72B0")
    ax.axvspan(1, 6, alpha=0.07, color="green", label="Powerplay (1–6)")
    ax.axvspan(7, 15, alpha=0.07, color="orange", label="Middle Overs (7–15)")
    ax.axvspan(16, 20, alpha=0.07, color="red", label="Death Overs (16–20)")
    ax.set_title("Average Run Rate Per Over — 1st Innings (All Seasons)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Over")
    ax.set_ylabel("Avg Runs")
    ax.legend()
    _save(fig, "06_over_run_rate.png")


# ─────────────────────────────────────────────
# 7. Venue Heatmap (Average First-Innings Score)
# ─────────────────────────────────────────────
def plot_venue_heatmap(matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    first_inn = deliveries[deliveries["inning"] == 1]
    match_totals = first_inn.groupby("match_id")["total_runs"].sum().reset_index()
    match_totals.columns = ["match_id", "first_innings_total"]

    id_col = "id" if "id" in matches.columns else matches.index.name
    venue_col = "venue" if "venue" in matches.columns else "city"

    merged = match_totals.merge(
        matches[[id_col, venue_col]].rename(columns={id_col: "match_id"}),
        on="match_id",
    )
    venue_avg = (
        merged.groupby(venue_col)["first_innings_total"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    venue_avg.columns = ["venue", "avg_score"]

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=venue_avg, y="venue", x="avg_score", palette="YlOrRd_r", ax=ax)
    ax.set_title("Top 15 IPL Venues by Average First-Innings Score", fontsize=14, fontweight="bold")
    ax.set_xlabel("Average Score")
    ax.set_ylabel("Venue")
    _save(fig, "07_venue_avg_score.png")


# ─────────────────────────────────────────────
# 8. Season-wise Match Count
# ─────────────────────────────────────────────
def plot_season_matches(matches: pd.DataFrame) -> None:
    season_counts = matches["season"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(season_counts.index.astype(str), season_counts.values, color="#4C72B0")
    ax.set_title("Number of IPL Matches Per Season", fontsize=14, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Matches Played")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, "08_season_matches.png")


# ─────────────────────────────────────────────
# Run all EDA
# ─────────────────────────────────────────────
def run_all_eda(matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    print("\n── Generating EDA Charts ──")
    plot_team_win_percentage(matches)
    plot_top_batsmen(deliveries)
    plot_top_bowlers(deliveries)
    plot_toss_decision(matches)
    plot_toss_vs_win(matches)
    plot_over_run_rate(deliveries)
    plot_venue_heatmap(matches, deliveries)
    plot_season_matches(matches)
    print("── EDA complete. Charts saved to outputs/ ──\n")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all
    from preprocessing import clean_matches, clean_deliveries

    matches, deliveries = load_all()
    matches = clean_matches(matches)
    deliveries = clean_deliveries(deliveries)
    run_all_eda(matches, deliveries)
