<div align="center">

<img src="banner.png" alt="Who will leave next? Customer Churn Prediction" width="100%">

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

[🎯 Overview](#-overview) • [🏆 Results](#-results) • [💡 Insights](#-key-insights) • [🚀 Run it](#-run-it-locally)

</div>

## 📖 The story
| 😟 Problem | 🔍 Approach | ✅ Outcome |
|---|---|---|
| About 1 in 4 customers in this data left | Score every customer's churn risk | Contacting the riskiest 20% reaches 51% of churners |

<div align="center">
<img src="reports/dashboard.png" alt="Churn dashboard" width="90%">
</div>

---

## 🎯 Overview
A retention team cannot call every customer. This project scores each customer's **churn risk**, so the team knows whom to contact first.

> **Highlight:** the riskiest 20% of customers in the test set contain **51% of all churners**, about 2.5x better than random.

## ✨ Features
| | |
|---|---|
| 🔮 **Single prediction** | Enter customer details and get a churn probability |
| 📂 **Batch scoring** | Upload a CSV and download results sorted by risk |
| 📊 **Insights tab** | Dashboard, feature importance, confusion matrix, ROC curve |
| 🧪 **Tests** | Data, feature and prediction checks |

## 🏆 Results
Held-out test set of 1,409 customers. Final model: **Gradient Boosting**.

| ROC-AUC | PR-AUC | Recall | Precision | F1 |
|:---:|:---:|:---:|:---:|:---:|
| **0.846** | 0.661 | 0.754 | 0.564 | 0.645 |

<div align="center">
<img src="reports/confusion_matrix.png" alt="Confusion matrix" width="45%">
<img src="reports/roc_curve.png" alt="ROC curve" width="45%">
</div>

## 💡 Key insights
| Contract | Churn rate |
|---|:---:|
| Month-to-month | 🔴 **43%** |
| One year | 🟡 11% |
| Two year | 🟢 3% |

Top predictors: **Contract, tenure, InternetService, OnlineSecurity, TechSupport**

<div align="center">
<img src="reports/feature_importance.png" alt="Feature importance" width="75%">
</div>

## ⚙️ Pipeline
```mermaid
flowchart LR
  A[📄 Raw data] --> B[🧹 Cleaning] --> C[🛠️ Features] --> D[🔄 Scaling and encoding]
  D --> E[🤖 3 models, 5-fold CV] --> F[🎚️ Threshold 0.33] --> G[🚀 Streamlit app]
```

## 🚀 Run it locally
```bash
pip install -r requirements.txt
python -m src.train
python -m streamlit run app.py
```

## 📁 Project structure
```text
├── app.py          # Streamlit app
├── src/            # data, EDA, training, prediction, visuals
├── data/           # dataset
├── models/         # trained model
├── reports/        # charts and metrics
└── tests/          # tests
```

## ⚠️ Limitations
- Uses IBM sample data, a single snapshot, not live company data.
- Patterns show association, not cause. Retention offers should be A/B tested.

## 📚 Dataset
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), 7,043 customers.
