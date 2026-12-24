# Agentic Credit Risk & Fraud Detection Platform

An academic fraud detection prototype combining classical ML with 
a multi-agent LangGraph orchestration pipeline, SHAP explainability, 
and a real-time monitoring dashboard.

Built as a portfolio project to demonstrate: classical ML on tabular 
data, LangGraph multi-agent orchestration, and production 
deployment/monitoring.

---

## Verified scope and validation

- **Functional / data scope:** This is a group-project copy; the standalone economic-fraud news classifier is the separately documented contribution. The [saved transaction model log](notebooks/data/model_results/model_log.json) records a confusion-matrix test total of **118,108 transactions**.
- **Recorded performance:** The logged tuned XGBoost run at threshold 0.2161 reports **0.907 ROC-AUC**, **0.5758 PR-AUC**, 69.88% precision, 48.40% recall and 0.5719 F1. These are group-project offline results, not individual-contribution or live performance claims.
- **Automated validation:** No dedicated automated test suite or completed CI test run was located in this snapshot. No measured statement or branch coverage percentage was verified.
- **Measurement limits:** The original raw dataset and deployment load results are not included; no production capacity or code coverage is claimed.

## Architecture

IEEE-CIS Dataset (590k transactions)
↓
Data Layer

Time-based train/test split (80/20 by TransactionDT)
Feature engineering (rolling aggregates, frequency encoding,
missingness flags, time features)
SMOTE balancing (3.5% → 10% fraud in training set)
↓
Classical ML Core
XGBoost classifier
Optuna hyperparameter tuning (50 trials, 9 parameters)
Threshold optimization via precision-recall curve
↓
Explainability Layer
SHAP TreeExplainer (per-prediction feature attribution)
Global feature importance
↓
LangGraph Multi-Agent Pipeline
Risk Scorer Agent → fraud probability + risk tier
Explainer Agent → SHAP-based human-readable rationale
Policy Agent → approve / flag / deny decision
[conditional edge] → human review OR auto-approve
Report Agent → complete audit trail
↓
Deployment
FastAPI REST service (POST /predict, GET /health, GET /metrics)
Docker container (Dockerfile included)
Streamlit monitoring dashboard



---

## Model Performance

| Stage | AUC-ROC | AUC-PR | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost baseline | 0.9012 | 0.5246 | 0.8007 | 0.3253 | 0.4626 |
| Optuna tuned | 0.9070 | 0.5758 | 0.8335 | 0.3942 | 0.5352 |
| Optimal threshold (0.216) | 0.9070 | 0.5758 | 0.6990 | 0.4845 | 0.5723 |

**Key findings from EDA:**
- Fraud rate: 3.5% overall, ranging 2%–4.8% over 185 days (non-stationary)
- 214 columns with >50% missing values — handled with missingness flags
- TransactionAmt alone is a weak signal — fraud blends in on amount
- 4 of 6 engineered behavioral features appear in SHAP top 20

---

## Stack

| Layer | Technology |
|---|---|
| Data processing | pandas, numpy, scikit-learn |
| Imbalanced learning | imbalanced-learn (SMOTE) |
| ML model | XGBoost, LightGBM |
| Hyperparameter tuning | Optuna |
| Explainability | SHAP |
| Agent orchestration | LangGraph |
| API | FastAPI + uvicorn |
| Containerization | Docker |
| Dashboard | Streamlit + Plotly |

---

## Project Structure

fraud-detection-platform/
├── data/
│ ├── raw/ # original IEEE-CIS CSVs
│ └── processed/ # engineered, split, balanced data
├── notebooks/
│ ├── 01_eda.ipynb
│ ├── 02_preprocessing.ipynb
│ ├── 03_model.ipynb
│ ├── 04_shap.ipynb
│ └── 05_agents.ipynb
├── src/
│ ├── data/
│ │ ├── features.py # feature engineering
│ │ └── preprocessing.py # split, encode, SMOTE
│ ├── models/
│ │ ├── train.py # XGBoost + Optuna
│ │ └── evaluate.py # metrics + logging
│ ├── explainability/
│ │ └── shap_explainer.py
│ └── agents/
│ ├── state.py # shared state schema
│ ├── nodes.py # 4 agent nodes
│ └── graph.py # LangGraph state graph
├── api/
│ └── main.py # FastAPI app
├── dashboard/
│ └── app.py # Streamlit dashboard
├── docker/
│ └── Dockerfile
├── requirements.txt
└── README.md



---

## Setup

**1 — Clone and install:**
```bash
git clone <repo-url>
cd fraud-detection-platform
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

**2 — Download dataset:**

Download IEEE-CIS Fraud Detection from Kaggle:
`https://www.kaggle.com/c/ieee-fraud-detection`

Place files in `data/raw/`:

data/raw/train_transaction.csv
data/raw/train_identity.csv

## Live Demo
API: https://fraud-detection-platform-production.up.railway.app/health
Docs: https://fraud-detection-platform-production.up.railway.app/docs