"""EDA charts reports/ folder mein save karta hai."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import ROOT, load_data


def main():
    X, y = load_data()
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    for col in ["Contract", "InternetService", "PaymentMethod"]:
        ax = y.groupby(X[col]).mean().sort_values().plot.barh(figsize=(8, 3.5))
        ax.set_title(f"Churn rate by {col}")
        ax.set_xlabel("Churn rate")
        plt.tight_layout()
        plt.savefig(out / f"churn_by_{col}.png", dpi=120)
        plt.close()
    for col in ["tenure", "MonthlyCharges"]:
        plt.figure(figsize=(8, 3.5))
        for label, name in [(0, "Stayed"), (1, "Churned")]:
            plt.hist(X.loc[y == label, col], bins=30, alpha=0.6, label=name)
        plt.title(col)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / f"dist_{col}.png", dpi=120)
        plt.close()
    print(f"Overall churn rate: {y.mean():.1%}. Charts: {out}")


if __name__ == "__main__":
    main()
