"""Usage: python -m src.predict input.csv output.csv"""
import sys
import joblib
import pandas as pd
from src.data import ROOT

MODEL_PATH = ROOT / "models" / "churn_model.joblib"


def predict(df, bundle=None):
    bundle = bundle or joblib.load(MODEL_PATH)
    X = df.drop(columns=["customerID", "Churn"], errors="ignore").copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(0)
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_probability"] = proba.round(4)
    out["will_churn"] = proba >= bundle["threshold"]
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    predict(pd.read_csv(sys.argv[1])).to_csv(sys.argv[2], index=False)
    print("Saved:", sys.argv[2])
