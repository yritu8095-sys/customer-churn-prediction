"""Data loading, cleaning aur feature engineering."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # TotalCharges text hai; naye customers (tenure 0) ke liye blank
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    X = df.drop(columns=["customerID", "Churn"])
    y = (df["Churn"] == "Yes").astype(int)
    return X, y


def add_features(X):
    """Training aur prediction dono mein yahi chalta hai (pipeline ke andar)."""
    X = X.copy()
    X["num_services"] = (X[SERVICES] == "Yes").sum(axis=1)
    X["avg_monthly_spend"] = X["TotalCharges"] / X["tenure"].clip(lower=1)
    return X
