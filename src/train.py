"""Models compare, tune, evaluate aur best model save karta hai."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, average_precision_score,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from src.data import ROOT, add_features, load_data

SEED = 42


def make_pipeline(model):
    prep = ColumnTransformer([
        ("num", StandardScaler(), selector(dtype_include=np.number)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         selector(dtype_exclude=np.number)),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", prep), ("model", model)])


CANDIDATES = {
    "logistic_regression": (LogisticRegression(max_iter=3000),
                            {"model__C": [0.1, 1, 10]}),
    "random_forest": (RandomForestClassifier(n_estimators=300, random_state=SEED),
                      {"model__max_depth": [6, 10, None], "model__min_samples_leaf": [3, 10]}),
    "gradient_boosting": (HistGradientBoostingClassifier(random_state=SEED),
                          {"model__learning_rate": [0.02, 0.05], "model__max_depth": [2, 3]}),
}


def main():
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    searches = {}
    for name, (model, grid) in CANDIDATES.items():
        s = GridSearchCV(make_pipeline(model), grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        searches[name] = s.fit(X_tr, y_tr)
        print(f"{name:22s} CV ROC-AUC = {s.best_score_:.4f}")

    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best = searches[best_name].best_estimator_

    # Threshold sirf training data se chuna, taaki test set saaf rahe
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thresholds = np.arange(0.10, 0.71, 0.01)
    threshold = float(max(thresholds, key=lambda t: f1_score(y_tr, oof >= t)))

    proba = best.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "model": best_name, "threshold": round(threshold, 2),
        "cv_roc_auc": {n: round(s.best_score_, 4) for n, s in searches.items()},
        "test_roc_auc": round(roc_auc_score(y_te, proba), 4),
        "test_pr_auc": round(average_precision_score(y_te, proba), 4),
        "test_precision": round(precision_score(y_te, pred), 4),
        "test_recall": round(recall_score(y_te, pred), 4),
        "test_f1": round(f1_score(y_te, pred), 4),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_te, pred, target_names=["Stayed", "Churned"]))

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["Stayed", "Churned"])
    plt.savefig(out / "confusion_matrix.png", dpi=120)
    plt.close()
    RocCurveDisplay.from_predictions(y_te, proba)
    plt.savefig(out / "roc_curve.png", dpi=120)
    plt.close()

    imp = permutation_importance(best, X_te, y_te, scoring="roc_auc",
                                 n_repeats=10, random_state=SEED)
    order = np.argsort(imp.importances_mean)[-10:]
    plt.figure(figsize=(8, 4))
    plt.barh(X.columns[order], imp.importances_mean[order])
    plt.title("Top features (permutation importance)")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=120)
    plt.close()
    print("Top features:", list(X.columns[order][::-1][:5]))

    joblib.dump({"pipeline": best, "threshold": threshold}, ROOT / "models" / "churn_model.joblib")


if __name__ == "__main__":
    main()
