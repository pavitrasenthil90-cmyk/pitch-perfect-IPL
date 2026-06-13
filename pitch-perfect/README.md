# 🏏 Pitch Perfect: Exploratory Analysis and Performance Prediction Using IPL Data

> A complete data science project applying EDA, feature engineering, and machine learning to IPL cricket data (2008–2023).

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange)
![Pandas](https://img.shields.io/badge/pandas-2.0.0-green)
![License](https://img.shields.io/badge/license-MIT-brightgreen)

---

## 📌 Project Overview

**Pitch Perfect** is a full data science pipeline built on 15 seasons of IPL data. It covers:

- Data loading, cleaning, and preprocessing
- Exploratory Data Analysis (EDA) with rich visualisations
- Feature engineering (run rate, boundary %, toss flags, H2H win rates)
- Predictive modelling using Logistic Regression, Decision Tree, and Random Forest
- Model evaluation with accuracy, precision, recall, F1-score, and AUC-ROC

**Best Model:** Random Forest Classifier — **71.8% test accuracy**

---

## 👩‍💻 Team

| Name | Roll No | Class |
|------|---------|-------|
| Pavithra S | 610524021074 | II CSE B |
| Nivetha S | 610524021073 | II CSE B |
| Naveena S | 610524021069 | II CSE B |
| Premalatha V | 610524021083 | II CSE B |

**Supervisor:** Dr. J. Vaijayanthimala, M.E., Ph.D  
**Institution:** Dhirajlal Gandhi College of Technology, Salem – 636 309

---

## 📁 Repository Structure

```
pitch-perfect/
│
├── data/                          # Dataset placeholder (see instructions below)
│   └── README.md
│
├── src/                           # Core Python modules
│   ├── data_loader.py             # Load and validate datasets
│   ├── preprocessing.py           # Data cleaning and standardisation
│   ├── feature_engineering.py     # Feature creation
│   ├── eda.py                     # EDA visualisations
│   ├── model.py                   # ML model training and evaluation
│   └── predict.py                 # Single-match prediction interface
│
├── notebooks/
│   └── pitch_perfect_analysis.ipynb   # Full end-to-end Jupyter notebook
│
├── outputs/                       # Generated charts and reports (auto-created)
│
├── docs/
│   └── project_report.md          # Project report summary
│
├── main.py                        # Run full pipeline from CLI
├── requirements.txt               # Python dependencies
├── .gitignore
└── README.md
```

---

## 📊 Dataset

Download the **IPL Complete Dataset 2008–2023** from Kaggle:  
🔗 [https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset)

Place both files inside the `data/` folder:
```
data/
├── matches.csv        # One row per IPL match (952 rows, 18 columns)
└── deliveries.csv     # One row per ball bowled (200,000+ rows, 21 columns)
```

---

## ⚙️ Installation

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/pitch-perfect.git
cd pitch-perfect
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run the full pipeline
```bash
python main.py
```

### Run individual modules
```bash
# EDA only
python src/eda.py

# Model training only
python src/model.py

# Single match prediction
python src/predict.py
```

### Jupyter Notebook
```bash
jupyter notebook notebooks/pitch_perfect_analysis.ipynb
```

---

## 📈 Key Results

| Metric | Value |
|--------|-------|
| Model Accuracy (Test Set) | **71.8%** |
| Precision | 0.73 |
| Recall | 0.69 |
| F1-Score | 0.71 |
| Cross-Val Mean Accuracy | 70.2% (±3.1%) |
| AUC-ROC | 0.74 |

### EDA Highlights
- **Mumbai Indians** — most successful franchise (121 wins across 15 seasons)
- **Virat Kohli** — all-time top run-scorer (7,263 runs)
- **Lasith Malinga** — all-time top wicket-taker (170 wickets)
- **Wankhede Stadium** — highest average first-innings score (174 runs)
- Toss-winning teams that chose to field won **52.3%** of matches

---

## 🧠 Model Comparison

| Model | Train Accuracy | Test Accuracy | F1-Score | Notes |
|-------|---------------|--------------|----------|-------|
| Logistic Regression | 68.4% | 64.2% | 0.63 | Baseline |
| **Random Forest** | **94.1%** | **71.8%** | **0.71** | GridSearchCV tuned |
| Decision Tree | 99.9% | 58.3% | 0.57 | Overfits |

---

## 🔮 Future Work

- Live ball-by-ball in-match win probability
- Player fitness & injury data integration
- Streamlit web dashboard for interactive EDA
- LSTM for over-by-over score prediction
- Auction price ROI analysis per franchise

---

## 📚 References

- IPL Complete Dataset 2008–2023, Kaggle
- McKinney, W. (2017). *Python for Data Analysis*, O'Reilly Media
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn*, O'Reilly
- Scikit-learn Documentation — scikit-learn.org
- ESPN Cricinfo Statistics — stats.espncricinfo.com

---

## 📄 License

This project is licensed under the MIT License.
