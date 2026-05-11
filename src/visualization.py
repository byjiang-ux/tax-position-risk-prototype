
import matplotlib.pyplot as plt
from pathlib import Path


def plot_roc(fpr_base, tpr_base, fpr_hybrid, tpr_hybrid):
    Path("outputs").mkdir(exist_ok=True)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr_base, tpr_base, label="Baseline")
    plt.plot(fpr_hybrid, tpr_hybrid, label="Hybrid")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()

    plt.savefig("outputs/roc_curve.png", dpi=200, bbox_inches="tight")
    plt.close()
