"""
preprocessing.py
----------------
Cleans and standardises the IPL datasets.
Handles null values, player name inconsistencies,
and team franchise renames.
"""

import pandas as pd
import numpy as np


# Franchise name standardisation map (historical renames)
TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Pune Warriors": "Pune Warriors India",
}


def clean_matches(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the matches DataFrame:
    - Drop rows with no winner (no-result matches)
    - Standardise team names across seasons
    - Fill minor nulls
    """
    original_len = len(df)

    # Drop rows with no winner recorded
    df = df.dropna(subset=["winner"]).copy()
    dropped = original_len - len(df)
    print(f"Null values handled: {dropped} rows dropped (no winner recorded). "
          f"Clean dataset: {len(df)} rows.")

    # Standardise team/franchise names
    for col in ["team1", "team2", "winner", "toss_winner"]:
        if col in df.columns:
            df[col] = df[col].replace(TEAM_NAME_MAP)

    # Fill city nulls with venue where possible
    if "city" in df.columns and "venue" in df.columns:
        df["city"] = df["city"].fillna(df["venue"].str.split(",").str[-1].str.strip())

    # Normalise toss_decision to lowercase
    if "toss_decision" in df.columns:
        df["toss_decision"] = df["toss_decision"].str.lower().str.strip()

    print("Player names standardised.")
    print("Data preprocessing completed.\n")
    return df


def clean_deliveries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the deliveries DataFrame:
    - Standardise player names (strip whitespace)
    - Fill null batsman_runs / total_runs with 0
    - Standardise dismissal_kind nulls
    """
    # Strip whitespace from player name columns
    for col in ["batsman", "bowler", "batting_team", "bowling_team"]:
        if col in df.columns:
            df[col] = df[col].str.strip()

    # Fill numeric nulls
    for col in ["batsman_runs", "extra_runs", "total_runs"]:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)

    # Standardise is_wicket
    if "is_wicket" in df.columns:
        df["is_wicket"] = df["is_wicket"].fillna(0).astype(int)

    # Fill dismissal_kind null as 'not out'
    if "dismissal_kind" in df.columns:
        df["dismissal_kind"] = df["dismissal_kind"].fillna("not out")

    return df


if __name__ == "__main__":
    from data_loader import load_all
    matches, deliveries = load_all()
    matches = clean_matches(matches)
    deliveries = clean_deliveries(deliveries)
    print(f"Cleaned matches shape : {matches.shape}")
    print(f"Cleaned deliveries shape : {deliveries.shape}")
