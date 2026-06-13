"""
model.py
--------
Trains and evaluates three ML models:
  - Logistic Regression (baseline)
  - Random Forest (best)
  - Decision Tree

Uses GridSearchCV with 5-fold cross-validation.
Saves model comparison results to outputs/model_results.csv.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
)

matplotlib.use("Agg")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
RANDOM_STATE = 42


def prepare_data(df: pd.DataFrame):
    """Return train/test splits."""
    subset = df[FEATURE_COLS + [TARGET_COL]].dropna()
    X = subset[FEATURE_COLS]
    y = subset[TARGET_COL]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def train_logistic_regression(X_train, y_train):
    """Train Logistic Regression baseline."""
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train, y_train)
    return lr


def train_decision_tree(X_train, y_train):
    """Train Decision Tree (note: overfits)."""
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    dt.fit(X_train, y_train)
    return dt


def train_random_forest(X_train, y_train):
    """Train Random Forest with GridSearchCV."""
    print("Training Random Forest Classifier...")
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, None],
    }
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    grid = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"Best Parameters: {grid.best_params_}")
    return grid.best_estimator_


def evaluate_model(model, X_test, y_test, name: str) -> dict:
    """Evaluate a model and print metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None

    print(f"\n── {name} ──")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    if auc:
        print(f"  AUC-ROC   : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Team2 Wins", "Team1 Wins"]))

    return {
        "Model": name,
        "Test Accuracy": round(acc * 100, 1),
        "Precision": round(prec, 2),
        "Recall": round(rec, 2),
        "F1-Score": round(f1, 2),
        "AUC-ROC": round(auc, 2) if auc else "N/A",
    }


def plot_feature_importance(model, feature_names: list) -> None:
    """Plot and save feature importance for Random Forest."""
    if not hasattr(model, "feature_importances_"):
        return
    importance = pd.Series(model.feature_importances_, index=feature_names).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    importance.plot(kind="barh", color="#4C72B0", ax=ax)
    ax.set_title("Feature Importance — Random Forest", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    path = os.path.join(OUTPUT_DIR, "09_feature_importance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ✔ Saved: outputs/09_feature_importance.png")


def plot_confusion_matrix(model, X_test, y_test, name: str, filename: str) -> None:
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=["Team2 Wins", "Team1 Wins"],
        cmap="Blues", ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {name}", fontsize=13, fontweight="bold")
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✔ Saved: outputs/{filename}")


def save_results(results: list) -> None:
    """Save model comparison table to CSV."""
    df = pd.DataFrame(results)
    path = os.path.join(OUTPUT_DIR, "model_results.csv")
    df.to_csv(path, index=False)
    print(f"\n  ✔ Model results saved: outputs/model_results.csv")
    print(df.to_string(index=False))


def run_all_models(df: pd.DataFrame) -> RandomForestClassifier:
    """Train all models, evaluate, and return the best model."""
    print("\n── Model Training & Evaluation ──")
    X_train, X_test, y_train, y_test = prepare_data(df)

    results = []

    lr = train_logistic_regression(X_train, y_train)
    results.append(evaluate_model(lr, X_test, y_test, "Logistic Regression"))

    dt = train_decision_tree(X_train, y_train)
    results.append(evaluate_model(dt, X_test, y_test, "Decision Tree"))
    plot_confusion_matrix(dt, X_test, y_test, "Decision Tree", "10_cm_decision_tree.png")

    rf = train_random_forest(X_train, y_train)
    results.append(evaluate_model(rf, X_test, y_test, "Random Forest"))
    plot_feature_importance(rf, FEATURE_COLS)
    plot_confusion_matrix(rf, X_test, y_test, "Random Forest", "11_cm_random_forest.png")

    # Cross-validation score for best model
    cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy")
    print(f"\nCross-Validation Score (Random Forest): {cv_scores.mean():.1%} ± {cv_scores.std():.1%}")
    print("Model evaluation completed successfully.\n")

    save_results(results)
    return rf


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all
    from preprocessing import clean_matches, clean_deliveries
    from feature_engineering import build_features

    matches, deliveries = load_all()
    matches = clean_matches(matches)
    deliveries = clean_deliveries(deliveries)
    featured = build_features(matches, deliveries)
    run_all_models(featured)
