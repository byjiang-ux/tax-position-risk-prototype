
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from data_generator import generate_dataset
from preprocessing import prepare_data
from baseline import train_baseline
from model import train_hybrid_model, augment_features
from evaluation import evaluate_model
from visualization import plot_roc


def main():
    df = generate_dataset()

    (
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    ) = prepare_data(df)

    baseline_model = train_baseline(X_train_scaled, y_train)

    baseline_metrics, fpr_base, tpr_base = evaluate_model(
        baseline_model,
        X_test_scaled,
        y_test
    )

    hybrid_model = train_hybrid_model(X_train, y_train)

    hybrid_metrics, fpr_hybrid, tpr_hybrid = evaluate_model(
        hybrid_model,
        X_test,
        y_test,
        hybrid=True,
        augment_fn=augment_features
    )

    print("\nBaseline Metrics")
    print(baseline_metrics)

    print("\nHybrid Metrics")
    print(hybrid_metrics)

    plot_roc(fpr_base, tpr_base, fpr_hybrid, tpr_hybrid)

    print("\nSaved ROC curve to outputs/roc_curve.png")


if __name__ == "__main__":
    main()
