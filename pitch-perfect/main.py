"""
main.py
-------
Full Pitch Perfect pipeline:
  1. Load datasets
  2. Preprocess
  3. EDA visualisations
  4. Feature engineering
  5. Model training & evaluation
  6. Demo prediction

Run:  python main.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import load_all
from preprocessing import clean_matches, clean_deliveries
from eda import run_all_eda
from feature_engineering import build_features
from model import run_all_models
from predict import demo_predict


def main():
    print("=" * 55)
    print("   PITCH PERFECT — IPL Data Science Pipeline")
    print("=" * 55)

    # ── Step 1: Load ──────────────────────────────────────
    matches, deliveries = load_all()

    # ── Step 2: Preprocess ────────────────────────────────
    matches = clean_matches(matches)
    deliveries = clean_deliveries(deliveries)

    # ── Step 3: EDA ───────────────────────────────────────
    run_all_eda(matches, deliveries)

    # ── Step 4: Feature Engineering ───────────────────────
    print("── Building Features ──")
    featured = build_features(matches, deliveries)
    print(f"Feature matrix ready: {featured.shape[0]} rows × 7 features\n")

    # ── Step 5: Model Training ────────────────────────────
    best_model = run_all_models(featured)

    # ── Step 6: Demo Prediction ───────────────────────────
    demo_predict(best_model)

    print("\n" + "=" * 55)
    print("  Pipeline complete. Check the outputs/ folder.")
    print("=" * 55)


if __name__ == "__main__":
    main()
