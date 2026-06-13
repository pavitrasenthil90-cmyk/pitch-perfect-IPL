"""
feature_engineering.py
-----------------------
Creates model-ready features from the cleaned IPL datasets:
- toss_winner_is_team1 flag
- toss_decision encoding
- Historical team win rates
- Venue average first-innings score
- Head-to-head win rate
- Season (year) encoding
"""

import pandas as pd
import numpy as np


def add_toss_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add toss-related binary features."""
    df = df.copy()
    df["toss_winner_is_team1"] = (df["toss_winner"] == df["team1"]).astype(int)
    df["toss_decision_bat"] = (df["toss_decision"] == "bat").astype(int)
    return df


def add_team_win_rates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add historical win rate for each team using expanding window
    (only past matches, no data leakage).
    """
    df = df.copy().sort_values("id" if "id" in df.columns else df.index.name or df.index)

    # Build a running wins and matches count per team
    all_teams = pd.concat([df["team1"], df["team2"]]).unique()
    win_count = {t: 0 for t in all_teams}
    match_count = {t: 0 for t in all_teams}

    team1_rates, team2_rates = [], []

    for _, row in df.iterrows():
        t1, t2 = row["team1"], row["team2"]

        # Record rates BEFORE updating (no leakage)
        r1 = win_count[t1] / match_count[t1] if match_count[t1] > 0 else 0.5
        r2 = win_count[t2] / match_count[t2] if match_count[t2] > 0 else 0.5
        team1_rates.append(r1)
        team2_rates.append(r2)

        # Update counts
        match_count[t1] += 1
        match_count[t2] += 1
        winner = row.get("winner", None)
        if pd.notna(winner):
            win_count[winner] += 1

    df["team1_win_rate"] = team1_rates
    df["team2_win_rate"] = team2_rates
    return df


def add_venue_avg_score(df: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """Add average first-innings score per venue."""
    # Calculate first-innings total per match
    first_innings = deliveries[deliveries["inning"] == 1]
    match_scores = (
        first_innings.groupby("match_id")["total_runs"]
        .sum()
        .reset_index()
        .rename(columns={"total_runs": "first_innings_total"})
    )

    # Merge with match venue
    venue_col = "venue" if "venue" in df.columns else "city"
    match_venue = df[["id" if "id" in df.columns else df.index.name, venue_col]].copy()
    match_venue.columns = ["match_id", "venue"]
    merged = match_scores.merge(match_venue, on="match_id", how="left")

    venue_avg = (
        merged.groupby("venue")["first_innings_total"]
        .mean()
        .reset_index()
        .rename(columns={"first_innings_total": "venue_avg_first_innings_score"})
    )

    id_col = "id" if "id" in df.columns else df.index.name
    df = df.merge(
        venue_avg,
        left_on=venue_col,
        right_on="venue",
        how="left",
        suffixes=("", "_drop"),
    )
    df = df.drop(columns=[c for c in df.columns if c.endswith("_drop")])
    df["venue_avg_first_innings_score"] = df["venue_avg_first_innings_score"].fillna(
        df["venue_avg_first_innings_score"].mean()
    )
    return df


def add_head_to_head(df: pd.DataFrame) -> pd.DataFrame:
    """Add head-to-head win rate of team1 vs team2 (no leakage)."""
    df = df.copy()
    h2h_wins: dict = {}
    h2h_matches: dict = {}
    rates = []

    for _, row in df.iterrows():
        t1, t2 = row["team1"], row["team2"]
        key = tuple(sorted([t1, t2]))

        total = h2h_matches.get(key, 0)
        t1_wins = h2h_wins.get((t1, t2), 0)
        rate = (t1_wins / total) if total > 0 else 0.5
        rates.append(rate)

        # Update
        h2h_matches[key] = total + 1
        winner = row.get("winner", None)
        if pd.notna(winner):
            h2h_wins[(winner, t2 if winner == t1 else t1)] = (
                h2h_wins.get((winner, t2 if winner == t1 else t1), 0) + 1
            )

    df["head_to_head_win_rate"] = rates
    return df


def add_season_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Encode season year as an integer feature."""
    df = df.copy()
    if "season" in df.columns:
        df["season_enc"] = pd.to_numeric(df["season"], errors="coerce").fillna(0).astype(int)
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary target: 1 if team1 wins, 0 otherwise."""
    df = df.copy()
    df["team1_win"] = (df["winner"] == df["team1"]).astype(int)
    return df


def build_features(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """Run all feature engineering steps and return model-ready DataFrame."""
    df = matches.copy()
    df = add_toss_features(df)
    df = add_team_win_rates(df)
    df = add_venue_avg_score(df, deliveries)
    df = add_head_to_head(df)
    df = add_season_encoding(df)
    df = add_target(df)
    return df


FEATURE_COLS = [
    "toss_winner_is_team1",
    "toss_decision_bat",
    "team1_win_rate",
    "team2_win_rate",
    "venue_avg_first_innings_score",
    "head_to_head_win_rate",
    "season_enc",
]
TARGET_COL = "team1_win"


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all
    from preprocessing import clean_matches, clean_deliveries

    matches, deliveries = load_all()
    matches = clean_matches(matches)
    deliveries = clean_deliveries(deliveries)
    featured = build_features(matches, deliveries)
    print(featured[FEATURE_COLS + [TARGET_COL]].head())
    print(f"\nFeature matrix shape: {featured[FEATURE_COLS].shape}")
