"""
predict.py
----------
Single-match prediction interface using the trained Random Forest model.
Can be run interactively from the command line.
"""

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))


def build_prediction_input(
    toss_winner_is_team1: int,
    toss_decision: str,
    team1_win_rate: float,
    team2_win_rate: float,
    venue_avg_score: float,
    head_to_head: float,
    season: int,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame for prediction."""
    return pd.DataFrame([{
        "toss_winner_is_team1": toss_winner_is_team1,
        "toss_decision_bat": 1 if toss_decision.lower() == "bat" else 0,
        "team1_win_rate": team1_win_rate,
        "team2_win_rate": team2_win_rate,
        "venue_avg_first_innings_score": venue_avg_score,
        "head_to_head_win_rate": head_to_head,
        "season_enc": season,
    }])


def predict_match(model, team1: str, team2: str, input_df: pd.DataFrame) -> None:
    """Run prediction and print result with confidence."""
    prediction = model.predict(input_df)[0]
    confidence = model.predict_proba(input_df)[0][prediction]
    predicted_winner = team1 if prediction == 1 else team2

    print(f"\nInput  : {team1} vs {team2}")
    print(f"Predicted Winner  : {predicted_winner}")
    print(f"Confidence Score  : {confidence:.2f}")


def interactive_predict(model) -> None:
    """Run an interactive CLI prediction session."""
    print("\n── IPL Match Predictor ──")
    print("Enter match details to predict the winner.\n")

    team1 = input("Team 1 name: ").strip()
    team2 = input("Team 2 name: ").strip()
    toss_winner = input(f"Toss winner ({team1} / {team2}): ").strip()
    toss_winner_is_t1 = 1 if toss_winner.lower() == team1.lower() else 0
    toss_decision = input("Toss decision (bat / field): ").strip()
    t1_wr = float(input(f"Historical win rate of {team1} (0.0–1.0): "))
    t2_wr = float(input(f"Historical win rate of {team2} (0.0–1.0): "))
    venue_avg = float(input("Venue average first-innings score: "))
    h2h = float(input(f"Head-to-head win rate for {team1} (0.0–1.0): "))
    season = int(input("Season year (e.g. 2023): "))

    input_df = build_prediction_input(
        toss_winner_is_t1, toss_decision, t1_wr, t2_wr, venue_avg, h2h, season
    )
    predict_match(model, team1, team2, input_df)


def demo_predict(model) -> None:
    """
    Demo prediction: MI vs CSK, MI won toss, chose to field.
    Uses approximate historical stats.
    """
    print("\n── Demo Prediction ──")
    input_df = build_prediction_input(
        toss_winner_is_team1=1,   # MI won toss
        toss_decision="field",
        team1_win_rate=0.60,      # MI historical ~60%
        team2_win_rate=0.57,      # CSK historical ~57%
        venue_avg_score=165.0,
        head_to_head=0.52,
        season=2023,
    )
    predict_match(model, "Mumbai Indians", "Chennai Super Kings", input_df)


if __name__ == "__main__":
    from data_loader import load_all
    from preprocessing import clean_matches, clean_deliveries
    from feature_engineering import build_features
    from model import run_all_models

    matches, deliveries = load_all()
    matches = clean_matches(matches)
    deliveries = clean_deliveries(deliveries)
    featured = build_features(matches, deliveries)
    trained_model = run_all_models(featured)

    demo_predict(trained_model)

    run_interactive = input("\nRun interactive predictor? (y/n): ").strip().lower()
    if run_interactive == "y":
        interactive_predict(trained_model)
