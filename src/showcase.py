"""Dashboard aur LinkedIn cover banata hai (train ke baad chalao)."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from src.data import ROOT, load_data

BG, CARD, TXT, MUTED, RED, TEAL = "#0f172a", "#1e293b", "#f8fafc", "#94a3b8", "#fb7185", "#2dd4bf"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": CARD, "text.color": TXT,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": CARD, "font.size": 11})


def main():
    X, y = load_data()
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    bundle = joblib.load(ROOT / "models" / "churn_model.joblib")
    proba = bundle["pipeline"].predict_proba(X_te)[:, 1]
    hits = y_te.to_numpy()[np.argsort(-proba)]
    frac = np.arange(1, len(hits) + 1) / len(hits)
    gain = hits.cumsum() / hits.sum()
    top20 = float(gain[int(0.2 * len(hits)) - 1])
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    kpis = [(f"{y.mean():.1%}", "customers churn"), (f"{m['test_roc_auc']:.3f}", "test ROC-AUC"),
            (f"{m['test_recall']:.0%}", "churners caught"), (f"{top20:.0%}", "churners in top 20% risk")]

    def kpi_row(fig, bottom, height, size):
        for i, (value, label) in enumerate(kpis):
            ax = fig.add_axes([0.04 + i * 0.235, bottom, 0.215, height])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.62, value, ha="center", va="center", fontsize=size,
                    weight="bold", color=TEAL, transform=ax.transAxes)
            ax.text(0.5, 0.2, label, ha="center", color=MUTED, fontsize=11, transform=ax.transAxes)

    def gains(ax):
        ax.plot(frac * 100, gain * 100, color=TEAL, lw=3, label="Model")
        ax.plot([0, 100], [0, 100], "--", color=MUTED, label="Random")
        ax.scatter([20], [top20 * 100], color=RED, s=70, zorder=3)
        ax.set_title("Cumulative gains (test set)", weight="bold")
        ax.set_xlabel("% customers contacted")
        ax.set_ylabel("% churners reached")
        ax.legend(frameon=False)

    def contract(ax):
        rate = y.groupby(X["Contract"]).mean() * 100
        bars = ax.bar(rate.index, rate.values, color=[RED, TEAL, TEAL])
        ax.bar_label(bars, fmt="%.0f%%", color=TXT, padding=2)
        ax.set_title("Churn rate by contract", weight="bold")
        ax.set_ylim(0, rate.max() * 1.2)

    for name, size, title_y in [("dashboard", (12, 7.5), 0.94), ("linkedin_cover", (12, 6.27), 0.91)]:
        fig = plt.figure(figsize=size)
        fig.text(0.04, title_y, "Customer Churn Prediction", fontsize=26, weight="bold")
        fig.text(0.04, title_y - 0.055, "Who is likely to leave? | IBM Telco sample data, 7,043 customers",
                 color=MUTED, fontsize=13)
        kpi_row(fig, 0.62, 0.18, 30)
        gains(fig.add_axes([0.08, 0.1, 0.4, 0.41]))
        contract(fig.add_axes([0.56, 0.1, 0.4, 0.41]))
        fig.savefig(ROOT / "reports" / f"{name}.png", dpi=100)
        plt.close(fig)
    print("top20 capture:", round(top20, 4))
    print(y.groupby(X["Contract"]).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
