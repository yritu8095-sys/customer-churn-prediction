import pandas as pd
import pytest
from src.data import DATA_PATH, add_features, load_data
from src.predict import MODEL_PATH, predict


def test_data_clean():
    X, y = load_data()
    assert len(X) == len(y)
    assert X.isna().sum().sum() == 0
    assert set(y) == {0, 1}


def test_features():
    X, _ = load_data()
    assert {"num_services", "avg_monthly_spend"} <= set(add_features(X).columns)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained")
def test_predict():
    out = predict(pd.read_csv(DATA_PATH).head(20))
    assert out["churn_probability"].between(0, 1).all()
