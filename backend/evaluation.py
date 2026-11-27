
"""
Model performance evaluation.
"""


import numpy as np

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)
from sqlalchemy import text

from backend.database import SessionLocal


def evaluate_predictions(
    y_true,
    y_pred,
    y_score=None,
    positive_label=None
):
    """
    Calculate classification metrics.

    y_score should contain predicted probabilities for the
    positive class when binary classification is used.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    classes = np.unique(y_true)

    if positive_label is None:
        positive_label = classes[-1]

    if positive_label not in classes:
        raise ValueError("Positive label is not present in y_true.")

    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    results = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "classes": [str(label) for label in classes]
    }

    # Binary classification metrics
    if len(classes) == 2:
        negative_label = next(
            label for label in classes
            if label != positive_label
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[negative_label, positive_label]
        )

        tn, fp, fn, tp = matrix.ravel()

        false_positive_rate = (
            fp / (fp + tn)
            if (fp + tn) > 0 else 0.0
        )

        results["false_positive_rate"] = float(
            false_positive_rate
        )

        results["confusion_matrix"] = matrix.tolist()

        if y_score is not None:
            results["roc_auc"] = float(
                roc_auc_score(
                    y_true == positive_label,
                    y_score
                )
            )

    else:
        # Multiclass confusion matrix
        matrix = confusion_matrix(y_true, y_pred)
        results["confusion_matrix"] = matrix.tolist()

        results["false_positive_rate"] = None

    return results


def get_model_metrics(run_id):
    """
    Retrieve the stored results of one training run.
    """

    with SessionLocal() as session:
        result = session.execute(
            text("""
                SELECT *
                FROM training_run
                WHERE run_id = :run_id
            """),
            {"run_id": run_id}
        )

        row = result.mappings().first()

    return dict(row) if row else None


def compare_training_runs(run_ids):
    """
    Retrieve and compare the metrics of multiple training runs.
    """

    if not run_ids:
        return pd.DataFrame()

    with SessionLocal() as session:
        result = session.execute(
            text("""
                SELECT
                    tr.run_id,
                    tr.model_id,
                    m.model_type,
                    tr.dataset_id,
                    tr.status,
                    tr.run_accuracy,
                    tr.run_precision,
                    tr.run_recall,
                    tr.run_f1_score,
                    tr.run_false_positive_rate,
                    tr.created_at
                FROM training_run tr
                JOIN model m
                    ON tr.model_id = m.model_id
                WHERE tr.run_id = ANY(:run_ids)
                ORDER BY tr.created_at DESC
            """),
            {"run_ids": run_ids}
        )

        rows = [dict(row) for row in result.mappings().all()]

    return pd.DataFrame(rows)
