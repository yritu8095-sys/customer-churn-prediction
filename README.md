<div align="center">

# 📉 Customer Churn Prediction
**Customer ke jaane se pehle pata karo**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)

</div>

![Dashboard](reports/dashboard.png)

## 🎯 Business problem
A retention team cannot call everyone. This model ranks customers by churn risk so the team knows whom to contact first.
On the test set, **the riskiest 20% of customers contain 51% of all churners**, about 2.5x better than picking at random.

## ⚙️ How it works
```mermaid
flowchart LR
  A[Raw data] --> B[Cleaning] --> C[Feature engineering] --> D[Preprocessing pipeline]
  D --> E[3 models + 5-fold CV] --> F[Threshold tuning] --> G[Streamlit app]
```

## 📊 Results (held-out test set, 1,409 customers)
| ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| 0.846 | 0.661 | 0.754 | 0.564 | 0.645 |

Final model: Gradient Boosting. All three models scored close (CV ROC-AUC 0.846 to 0.849).

## 💡 Insights
- Month-to-month customers churn at **43%**, against 11% (one year) and 3% (two year).
- Top predictors: Contract, tenure, InternetService, OnlineSecurity, TechSupport.
- Idea to test: offer month-to-month customers an incentive to move to yearly plans.

![Feature importance](reports/feature_importance.png)

## 🚀 Quick start
```bash
pip install -r requirements.txt
python -m src.train
python -m src.showcase
streamlit run app.py
```
Batch scoring: `python -m src.predict data/telco_churn.csv predictions.csv`
Tests: `python -m pytest`

## 📁 Structure
```
app.py      Streamlit app
src/        data, EDA, training, prediction, visuals
data/       dataset
models/     trained model
reports/    charts and metrics
tests/      unit tests
```

## ⚠️ Limitations
- IBM sample data, a single snapshot, not a live company dataset.
- Associations are not causes. Test retention offers with an A/B experiment.

## 📚 Data
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
