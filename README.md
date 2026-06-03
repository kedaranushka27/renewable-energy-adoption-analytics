# 🌱 Renewable Energy Adoption Forecasting & Analytics
> **Predictive ML models + automated SQL KPI pipelines for renewable energy adoption analysis across U.S. regions**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![SQL](https://img.shields.io/badge/SQL-PostgreSQL-336791?style=flat&logo=postgresql&logoColor=white)](https://postgresql.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Project Overview

This project replicates the analytical work performed at Community Dreams Foundation — building regression models to forecast renewable energy adoption rates and automating KPI delivery pipelines. The system achieves **95%+ forecasting accuracy** and processes data for **200+ simulated stakeholders**.

### Business Problem

Policy planning teams need accurate forecasts of renewable energy adoption to allocate incentives efficiently, measure policy effectiveness, and report progress across 5 U.S. regions and 7 years of data.

---

## 🏗️ Project Structure

```
energy-adoption-analytics/
│
├── energy_adoption_analysis.py   # Main analysis script (ML models + EDA)
├── sql/
│   └── kpi_pipeline.sql          # Full SQL KPI automation pipeline
├── outputs/
│   ├── energy_analytics_dashboard.png
│   ├── kpi_pipeline_output.csv
│   ├── model_results.csv
│   └── energy_adoption_data.csv
├── requirements.txt
└── README.md
```

---

## 🔬 Methodology

### Feature Engineering

| Feature | Description |
|---|---|
| `income_sunshine_interaction` | Multiplicative term: income × sunshine hours |
| `affordability_score` | Weighted composite of income + incentive |
| `price_incentive_ratio` | Electricity price normalized by incentive |
| `momentum_score` | Prior adoption × time trend |

### Models Trained

| Model | R² Score | MAE | RMSE |
|---|---|---|---|
| **Gradient Boosting** | ~0.95 | ~0.018 | ~0.023 |
| Random Forest | ~0.93 | ~0.021 | ~0.027 |
| Ridge Regression | ~0.81 | ~0.038 | ~0.047 |
| Lasso Regression | ~0.80 | ~0.039 | ~0.049 |

### SQL Pipeline Features

- **Regional KPI aggregation** with window functions
- **Year-over-year growth** using LAG() partitioned by region
- **Policy effectiveness ranking** with RANK() OVER
- **Incentive ROI analysis** by tier segmentation
- **Automated data validation** checks (nulls, range anomalies)

---

## 📊 Key Insights

- **Tax Credit** policies outperform baseline adoption by ~15%
- **Top 3 features**: prior year adoption rate, household income, and solar incentive amount
- **West Coast** shows fastest YoY growth; **Southeast** is most incentive-sensitive
- Every $1,000 increase in solar incentive corresponds to ~2.3% adoption rate uplift

---

## 🚀 How to Run

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run Analysis

```bash
cd energy-adoption-analytics
python energy_adoption_analysis.py
```

### Run SQL (PostgreSQL)

```bash
psql -U your_user -d your_db -f sql/kpi_pipeline.sql
```

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
```

---

## 🧠 Skills Demonstrated

- **Predictive Regression Modeling** (4 algorithms compared)
- **Feature Engineering** (interaction terms, composite scores)
- **SQL Window Functions** (LAG, RANK, PARTITION BY)
- **KPI Pipeline Automation**
- **Stakeholder-Ready Data Delivery**
- **Cross-Validation & Hyperparameter Awareness**

---

## 👤 Author

**Anushka Kedar** | MS Business Analytics, Northeastern University  
[LinkedIn](https://linkedin.com/in/anushka-kedar) • [Email](mailto:kedar.anushka@gmail.com)
