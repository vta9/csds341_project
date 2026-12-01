
"""
Dataset quality validation.
"""

import json

import numpy as np
import pandas as pd
from sqlalchemy import text

from backend.database import SessionLocal
from backend.datasets import get_dataset


# get_validation() in functions.sql returns a bare RECORD, so PostgreSQL needs
# the column list spelled out when it is called in a FROM clause.
_VALIDATION_COLUMNS = (
    "validation_id integer, dataset_id integer, quality_score numeric, "
    "results jsonb, validated_at timestamp"
)


def validate_dataset(dataset_id, target_column=None):
    """
    Assess dataset quality and save the results in PostgreSQL.

    target_column is optional. If supplied, class distribution
    and imbalance information are also calculated.
    """

    df = get_dataset(dataset_id)

    # Missing values
    missing_by_column = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())

    total_cells = df.shape[0] * df.shape[1]

    missing_percentage = (
        total_missing / total_cells * 100
        if total_cells > 0 else 0
    )

    # Duplicate rows
    duplicate_count = int(df.duplicated().sum())

    duplicate_percentage = (
        duplicate_count / len(df) * 100
        if len(df) > 0 else 0
    )

    # Number of unique values per column
    unique_counts = {
        column: int(df[column].nunique())
        for column in df.columns
    }

    # Optional target-column analysis
    class_distribution = None
    imbalance_ratio = None

    if target_column is not None:
        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        class_counts = df[target_column].value_counts(
            dropna=False
        )

        class_distribution = {
            str(label): int(count)
            for label, count in class_counts.items()
        }

        nonzero_counts = [
            count for count in class_counts.values if count > 0
        ]

        if len(nonzero_counts) > 1:
            imbalance_ratio = (
                max(nonzero_counts) / min(nonzero_counts)
            )

    # Simple preliminary quality score
    missing_penalty = 1.5 * missing_percentage
    
    duplicate_penalty = 1.0 * duplicate_percentage
    
    imbalance_penalty = 0
    
    if target_column is not None and class_distribution is not None:
        non_missing_counts = (
            df[target_column]
            .dropna()
            .value_counts()
            .to_numpy(dtype = float)
        )
        
        if len(non_missing_counts) <= 1:
            imbalance_penalty = 30
            
        else:
            probabilities = (
                non_missing_counts / non_missing_counts.sum()
            )
            
            entropy = -sum(
                p * np.log2(p)
                for p in probabilities
                if p > 0
            )
            
            max_entropy = np.log2(len(probabilities))
            
            normalized_entropy = entropy / max_entropy
            
            imbalance_penalty = (
                30 * (1 - normalized_entropy)
            )
            
    quality_score = max(
        0,
        min(
            100,
            round(
                100
                - missing_penalty
                -duplicate_penalty
                -imbalance_penalty
            )
        )
    )

    validation_results = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_values": {
            "total": total_missing,
            "percentage": round(missing_percentage, 2),
            "by_column": {
                column: int(count)
                for column, count in missing_by_column.items()
            }
        },
        "duplicate_rows": {
            "count": duplicate_count,
            "percentage": round(duplicate_percentage, 2)
        },
        "unique_counts": unique_counts,
        "target_column": target_column,
        "class_distribution": class_distribution,
        "imbalance_ratio": (
            round(float(imbalance_ratio), 2)
            if imbalance_ratio is not None else None
        )
    }

    # Save validation results
    with SessionLocal.begin() as session:
        result = session.execute(
            text("SELECT save_validation(:dataset_id, :quality_score, :validation_results)"),
            {
                "dataset_id": dataset_id,
                "quality_score": quality_score,
                "validation_results": json.dumps(validation_results)
            }
        )

        validation_id = result.scalar_one()

    return {
        "validation_id": validation_id,
        "dataset_id": dataset_id,
        "quality_score": quality_score,
        **validation_results
    }


def get_validation_results(validation_id):
    """
    Retrieve one dataset validation record.
    """

    with SessionLocal() as session:
        result = session.execute(
            text(
                "SELECT * FROM get_validation(:validation_id) "
                f"AS t({_VALIDATION_COLUMNS})"
            ),
            {"validation_id": validation_id}
        )

        row = result.mappings().first()

    # A RECORD-returning function yields one all-NULL row when nothing matches.
    if row is None or row["validation_id"] is None:
        return None

    return dict(row)


def get_dataset_validations(dataset_id):
    """
    Retrieve all validation records for a dataset.
    """

    with SessionLocal() as session:
        result = session.execute(
            text( "SELECT * FROM get_dataset_validations(:dataset_id)" ),
            {"dataset_id": dataset_id}
        )

        return [dict(row) for row in result.mappings().all()]