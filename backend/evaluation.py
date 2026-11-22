
"""
Model performance evaluation.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

from backend import database


def evaluate_predictions(y_true, y_pred, y_score=None, positive_label=None):
    """
    Calculate model performance metrics.

    For binary classification, the default positive class
    is the last class in sorted class order.

    For multiclass classification, precision, recall, and
    F1 use macro averaging. FPR and ROC AUC are omitted.
    """

    classes = np.unique(y_true)
    is_binary = len(classes) == 2

    if is_binary:
        if positive_label is None:
            positive_label = classes[-1]

        if positive_label not in classes:
            raise ValueError("Positive label is not present in y_true.")

        precision = precision_score(
            y_true, y_pred,
            average="binary",
            pos_label=positive_label,
            zero_division=0
        )

        recall = recall_score(
            y_true, y_pred,
            average="binary",
            pos_label=positive_label,
            zero_division=0
        )

        f1 = f1_score(
            y_true, y_pred,
            average="binary",
            pos_label=positive_label,
            zero_division=0
        )

        # Arrange the confusion matrix as TN, FP, FN, TP.
        negative_label = next(
            label for label in classes
            if label != positive_label
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[negative_label, positive_label]
        ).ravel()

        false_positive_rate = (
            fp / (fp + tn) if (fp + tn) > 0 else 0.0
        )

        if y_score is not None:
            auc_roc = roc_auc_score(
                y_true == positive_label,
                y_score
            )
        else:
            auc_roc = None

    else:
        precision = precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )

        false_positive_rate = None
        auc_roc = None
        tn = fp = fn = tp = None

    matrix = confusion_matrix(
        y_true, y_pred, labels=classes
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "false_positive_rate": (
            float(false_positive_rate)
            if false_positive_rate is not None else None
        ),
        "auc_roc": (
            float(auc_roc) if auc_roc is not None else None
        ),
        "confusion_matrix": matrix.tolist(),
        "class_labels": classes.tolist(),
        "positive_label": (
            positive_label if is_binary else None
        )
    }


def get_model_metrics(run_id):
    """Retrieve metrics from a completed training run."""

    run = database.get_record("training_runs", run_id)

    if run is None:
        raise ValueError(f"Training run {run_id} not found.")

    if run["status"] != "completed":
        raise ValueError("Training run has not completed.")

    return run["results"]


def compare_training_runs(run_ids):
    """Compare evaluation metrics across training runs."""

    comparison = []

    for run_id in run_ids:

        run = database.get_record("training_runs", run_id)

        if run is None:
            raise ValueError(f"Training run {run_id} not found.")

        if run["status"] != "completed":
            continue

        metrics = run["results"]

        comparison.append({
            "run_id": run_id,
            "model_id": run["model_id"],
            "dataset_id": run["dataset_id"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "false_positive_rate": metrics["false_positive_rate"],
            "auc_roc": metrics["auc_roc"]
        })

    return comparison
