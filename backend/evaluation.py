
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


# get_training_run() in functions.sql returns a bare RECORD, so PostgreSQL
# needs the column list spelled out when it is called in a FROM clause.
_RUN_COLUMNS = (
    "run_id integer, model_id integer, dataset_id integer, status text, "
    " accuracy double precision, precision double precision, "
    "recall double precision, f1_score double precision, results jsonb, run_at timestamp"
)



def evaluate_predictions(
    y_true,
    y_pred,
    y_score=None,
    positive_label=None
):
    """
    Evaluate binary or multiclass classification predictions.

    Binary:
        Accuracy, precision, recall, F1, FPR, ROC AUC.

    Multiclass:
        Accuracy, macro precision, macro recall, macro F1,
        confusion matrix.
    """

    classes = np.unique(y_true)
    num_classes = len(classes)

    if num_classes < 2:
        raise ValueError("Evaluation requires at least two classes.")

    # Metrics common to both classification types.
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "recall": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "f1_score": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=classes
        ).tolist(),
        "false_positive_rate": None,
        "roc_auc": None
    }

    if num_classes == 2:
        # Binary classification
        if positive_label is None:
            positive_label = classes[-1]

        if positive_label not in classes:
            raise ValueError(
                f"Invalid positive label: {positive_label}. "
                f"Available classes: {list(classes)}"
            )

        negative_label = next(
            label for label in classes if label != positive_label
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[negative_label, positive_label]
        ).ravel()

        # For binary problems, report precision, recall and F1 for the
        # positive class so they line up with the false positive rate.
        metrics["precision"] = float(precision_score(
            y_true, y_pred, pos_label=positive_label,
            average="binary", zero_division=0
        ))
        metrics["recall"] = float(recall_score(
            y_true, y_pred, pos_label=positive_label,
            average="binary", zero_division=0
        ))
        metrics["f1_score"] = float(f1_score(
            y_true, y_pred, pos_label=positive_label,
            average="binary", zero_division=0
        ))

        metrics["false_positive_rate"] = (
            float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        )

        if y_score is not None:
            metrics["roc_auc"] = float(
                roc_auc_score(
                    (np.asarray(y_true) == positive_label).astype(int),
                    y_score
                )
            )

    return metrics



def get_model_metrics(run_id):
    """
    Retrieve the stored results of one training run.
    """

    with SessionLocal() as session:
        result = session.execute(
            text(
                "SELECT * FROM get_training_run(:run_id) "
                f"AS t({_RUN_COLUMNS})"
            ),
            {"run_id": run_id}
        )

        row = result.mappings().first()

    # A RECORD-returning function yields one all-NULL row when nothing matches.
    if row is None or row["run_id"] is None:
        return None

    return dict(row)


def compare_training_runs(run_ids):
    """
    Retrieve and compare the metrics of multiple training runs.
    """

    if not run_ids:
        return pd.DataFrame()

    with SessionLocal() as session:
        result = session.execute(
            text("SELECT * FROM get_training_runs(:run_ids)"),
            {"run_ids": run_ids}
        )

        rows = [dict(row) for row in result.mappings().all()]

    return pd.DataFrame(rows)

def get_best_models(
    num_models=5,
    model_type=None,
    fpr_weight=1.0,
    acc_weight=1.0,
    prec_weight=0.0,
    rec_weight=0.0,
    f1_weight=1.0
):
    """
    Retrieve the best-performing model configurations.

    Optionally filter by model type. Performance is calculated
    using the weighted metrics defined in the SQL function.
    """

    with SessionLocal() as session:

        if model_type is None:
            query = text("""
                SELECT *
                FROM get_best_models(
                    :num_models, :fpr_weight, :acc_weight,
                    :prec_weight, :rec_weight, :f1_weight
                )
            """)
            params = {
                "num_models": num_models,
                "fpr_weight": fpr_weight,
                "acc_weight": acc_weight,
                "prec_weight": prec_weight,
                "rec_weight": rec_weight,
                "f1_weight": f1_weight
            }

        else:
            query = text("""
                SELECT *
                FROM get_best_models(
                    :num_models, :model_type, :fpr_weight,
                    :acc_weight, :prec_weight, :rec_weight, :f1_weight
                )
            """)
            params = {
                "num_models": num_models,
                "model_type": model_type,
                "fpr_weight": fpr_weight,
                "acc_weight": acc_weight,
                "prec_weight": prec_weight,
                "rec_weight": rec_weight,
                "f1_weight": f1_weight
            }

        result = session.execute(query, params)
        rows = [dict(row) for row in result.mappings().all()]

    return pd.DataFrame(rows)

def get_best_combinations(
    num_combos=5,
    fpr_weight=1.0,
    acc_weight=1.0,
    prec_weight=0.0,
    rec_weight=0.0,
    f1_weight=1.0
):
    """
    Retrieve the best-performing dataset/model combinations.
    """

    with SessionLocal() as session:
        result = session.execute(
            text("""
                SELECT *
                FROM get_best_combinations(
                    :num_combos, :fpr_weight, :acc_weight,
                    :prec_weight, :rec_weight, :f1_weight
                ) AS t(
                    dataset_id INTEGER,
                    model_id INTEGER,
                    avg_performance_score NUMERIC
                )
            """),
            {
                "num_combos": num_combos,
                "fpr_weight": fpr_weight,
                "acc_weight": acc_weight,
                "prec_weight": prec_weight,
                "rec_weight": rec_weight,
                "f1_weight": f1_weight
            }
        )

        rows = [dict(row) for row in result.mappings().all()]

    return pd.DataFrame(rows)

def get_highest_quality_datasets(num_datasets=5):
    """
    Retrieve datasets with the highest validation quality scores.
    """

    with SessionLocal() as session:
        result = session.execute(
            text("""
                SELECT *
                FROM get_highest_quality_datasets(:num_datasets)
            """),
            {"num_datasets": num_datasets}
        )

        rows = [dict(row) for row in result.mappings().all()]

    return pd.DataFrame(rows)

def get_best_performing_datasets(
    num_datasets=5,
    fpr_weight=1.0,
    acc_weight=1.0,
    prec_weight=0.0,
    rec_weight=0.0,
    f1_weight=1.0
):
    """
    Retrieve datasets ranked by their weighted model performance.
    """

    with SessionLocal() as session:
        result = session.execute(
            text("""
                SELECT *
                FROM get_best_performing_datasets(
                    :num_datasets, :fpr_weight, :acc_weight,
                    :prec_weight, :rec_weight, :f1_weight
                )
            """),
            {
                "num_datasets": num_datasets,
                "fpr_weight": fpr_weight,
                "acc_weight": acc_weight,
                "prec_weight": prec_weight,
                "rec_weight": rec_weight,
                "f1_weight": f1_weight
            }
        )

        rows = [dict(row) for row in result.mappings().all()]

    return pd.DataFrame(rows)