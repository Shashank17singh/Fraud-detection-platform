# Agentic Credit Risk & Fraud Detection Platform

A production-grade fraud detection system combining classical ML with 
a multi-agent LangGraph orchestration pipeline, SHAP explainability, 
and a real-time monitoring dashboard.

Built as a portfolio project to demonstrate: classical ML on tabular 
data, LangGraph multi-agent orchestration, and production 
deployment/monitoring.

## Live Demo
API: https://fraud-detection-platform-production.up.railway.app/health

Docs: https://fraud-detection-platform-production.up.railway.app/docs

---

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



