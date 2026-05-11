
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)


def evaluate_model(model, X, y, hybrid=False, augment_fn=None):
    if hybrid:
        X = augment_fn(X)

    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)

    metrics = {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds),
        "recall": recall_score(y, preds),
        "f1": f1_score(y, preds),
        "roc_auc": roc_auc_score(y, probs),
    }

    fpr, tpr, _ = roc_curve(y, probs)

    return metrics, fpr, tpr
