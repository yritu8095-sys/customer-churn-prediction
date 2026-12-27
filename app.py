"""Run: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st
from src.data import ROOT, load_data
from src.predict import MODEL_PATH, predict

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Predictor")
st.caption("Customer ki details bharo aur churn risk dekho")
if not MODEL_PATH.exists():
    st.error("Pehle model train karo: python -m src.train")
    st.stop()
bundle = joblib.load(MODEL_PATH)
X, _ = load_data()

single, batch, insights = st.tabs(["Ek customer", "CSV upload", "Insights"])
with single:
    row = {}
    cols = st.columns(3)
    for i, c in enumerate(X.columns):
        box = cols[i % 3]
        if c == "SeniorCitizen":
            row[c] = box.selectbox(c, [0, 1])
        elif pd.api.types.is_numeric_dtype(X[c]):
            row[c] = box.number_input(c, min_value=0.0, value=float(X[c].median()))
        else:
            row[c] = box.selectbox(c, sorted(X[c].unique()))
    if st.button("Predict"):
        r = predict(pd.DataFrame([row]), bundle).iloc[0]
        st.metric("Churn probability", f"{r.churn_probability:.1%}")
        st.progress(float(r.churn_probability))
        if r.will_churn:
            st.warning("High risk: retention offer bhejo")
        else:
            st.success("Low risk")
with batch:
    f = st.file_uploader("Customers CSV", type="csv")
    if f:
        res = predict(pd.read_csv(f), bundle).sort_values("churn_probability", ascending=False)
        st.dataframe(res)
        st.download_button("Download results", res.to_csv(index=False), "predictions.csv")
with insights:
    for name in ["dashboard", "feature_importance", "confusion_matrix", "roc_curve"]:
        img = ROOT / "reports" / f"{name}.png"
        if img.exists():
            st.image(str(img))
