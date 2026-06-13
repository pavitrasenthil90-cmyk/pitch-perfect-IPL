# Pitch Perfect — Project Report Summary

**Course:** Fundamentals of Data Science  
**Supervisor:** Dr. J. Vaijayanthimala, M.E., Ph.D  
**Institution:** Dhirajlal Gandhi College of Technology, Salem – 636 309

---

## Abstract

The Indian Premier League (IPL) is one of the most data-intensive sporting events, producing vast datasets across matches, players, and venues. This project applies data science fundamentals — exploratory data analysis (EDA), feature engineering, and machine learning — to uncover performance patterns and predict match outcomes. Using IPL data from 2008–2023, the system analyses batting and bowling statistics, toss decisions, venue impact, and team win rates. A Random Forest model achieved **71.8% accuracy**, demonstrating the effectiveness of data-driven approaches in sports analytics.

---

## Problem Statement

- Raw IPL data contains hundreds of columns and millions of delivery records — patterns remain buried without systematic EDA.
- No lightweight, interpretable model exists for predicting match winners using publicly available data.
- Toss and venue bias are rarely quantified rigorously.
- Rolling player-form statistics are absent from raw datasets.
- Data quality issues: missing values, inconsistent player names, format changes across seasons.

---

## Objectives

- Load, clean, and preprocess IPL match and delivery datasets (2008–2023)
- Perform comprehensive EDA on batting, bowling, and team performance
- Visualise key trends: top run-scorers, wicket-takers, win rates by team and venue
- Engineer features: run rate, boundary %, death-over economy, H2H win rate
- Build and evaluate an ML model to predict IPL match winners
- Demonstrate practical data science skills applicable to real-world sports analytics

---

## System Architecture

| Layer | Component | Tools |
|-------|-----------|-------|
| 1 – Data Sources | matches.csv, deliveries.csv, Kaggle API | pandas, os |
| 2 – Preprocessing | Null handling, encoding, name standardisation | pandas, numpy |
| 3 – Feature Engg. | Run rate, boundary %, toss flag, H2H rate | pandas, numpy |
| 4A – EDA | Team wins, venue heat maps, player rankings | matplotlib, seaborn |
| 4B – ML Modelling | Logistic Regression, Random Forest, Decision Tree | scikit-learn |
| 5 – Evaluation | Accuracy, Precision, Recall, F1, AUC-ROC | scikit-learn |
| 6 – Output | Charts, CSV summaries, prediction reports | matplotlib, pandas |

---

## EDA Highlights

- **Mumbai Indians** lead all-time with win rate above 57%
- Toss-winning teams choosing to field win ~52.3% of matches (chi-square p < 0.05)
- **Wankhede Stadium** averages 174+ runs in the first innings
- **Virat Kohli** — all-time top run-scorer: 7,263 runs
- **Lasith Malinga** — all-time top wicket-taker: 170 wickets

---

## Model Comparison

| Model | Train Accuracy | Test Accuracy | F1-Score | Notes |
|-------|---------------|--------------|----------|-------|
| Logistic Regression | 68.4% | 64.2% | 0.63 | Baseline model |
| **Random Forest** | **94.1%** | **71.8%** | **0.71** | GridSearchCV tuned |
| Decision Tree | 99.9% | 58.3% | 0.57 | Overfits training data |

---

## Performance Metrics (Best Model)

| Metric | Value |
|--------|-------|
| Model Accuracy (Test Set) | 71.8% |
| Precision | 0.73 |
| Recall | 0.69 |
| F1-Score | 0.71 |
| Cross-Val Mean Accuracy | 70.2% ±3.1% |
| AUC-ROC | 0.74 |

---

## Future Work

- Incorporate live ball-by-ball data for in-match win probability
- Add player fitness and injury data
- Build a Streamlit web dashboard
- Apply LSTM for over-by-over score prediction
- Integrate auction price data for ROI analysis per franchise

---

## References

- IPL Complete Dataset 2008–2023, Kaggle — kaggle.com/datasets/patrickb1912/ipl-complete-dataset
- McKinney, W. (2017). *Python for Data Analysis*, O'Reilly Media.
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn*, O'Reilly.
- Scikit-learn Documentation — scikit-learn.org
- ESPN Cricinfo Statistics — stats.espncricinfo.com
