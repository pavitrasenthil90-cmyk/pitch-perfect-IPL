"""
data_loader.py
--------------
Loads and validates the IPL matches and deliveries datasets.
"""

import os
import pandas as pd


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MATCHES_PATH = os.path.join(DATA_DIR, "matches.csv")
DELIVERIES_PATH = os.path.join(DATA_DIR, "deliveries.csv")


def load_matches(path: str = MATCHES_PATH) -> pd.DataFrame:
    """Load matches.csv and return a DataFrame."""
    print("Loading IPL datasets...")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"matches.csv not found at '{path}'.\n"
            "Please download the dataset from Kaggle and place it in the data/ folder.\n"
            "URL: https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset"
        )
    df = pd.read_csv(path)
    print(f"matches.csv loaded successfully ({df.shape[0]} rows, {df.shape[1]} columns)")
    return df


def load_deliveries(path: str = DELIVERIES_PATH) -> pd.DataFrame:
    """Load deliveries.csv and return a DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"deliveries.csv not found at '{path}'.\n"
            "Please download the dataset from Kaggle and place it in the data/ folder.\n"
            "URL: https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset"
        )
    df = pd.read_csv(path)
    print(f"deliveries.csv loaded successfully ({df.shape[0]:,} rows, {df.shape[1]} columns)")
    return df


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both datasets and return (matches, deliveries)."""
    matches = load_matches()
    deliveries = load_deliveries()
    return matches, deliveries


if __name__ == "__main__":
    matches, deliveries = load_all()
    print("\nmatches.csv columns:", list(matches.columns))
    print("deliveries.csv columns:", list(deliveries.columns))
