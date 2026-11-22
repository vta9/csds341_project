
"""
Dataset quality validation.
"""

from backend import datasets, database


def validate_dataset(dataset_id, target_column=None):
    """
    Evaluate the quality of a registered dataset.

    Args:
        dataset_id: ID of the dataset.
        target_column: Optional classification target column.

    Returns:
        Dictionary containing validation results.
    """

    df = datasets.get_dataset(dataset_id)

    row_count = len(df)
    column_count = len(df.columns)

    # Missing values
    missing_counts = df.isnull().sum()

    missing_percentage = (
        df.isnull().sum().sum() / (row_count * column_count)
    ) * 100

    # Duplicate records
    duplicate_count = int(df.duplicated().sum())

    duplicate_percentage = (
        duplicate_count / row_count
    ) * 100

    # Unique values per column
    unique_counts = df.nunique().to_dict()

    # Class distribution, if a target column was provided
    class_distribution = None
    class_imbalance_ratio = None

    if target_column is not None:

        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        class_distribution = (
            df[target_column]
            .value_counts(dropna=False)
            .to_dict()
        )

        counts = df[target_column].value_counts()

        if len(counts) >= 2 and counts.min() > 0:
            class_imbalance_ratio = float(
                counts.min() / counts.max()
            )

    # Preliminary heuristic quality score
    quality_score = max(
        0,
        min(
            100,
            round(
                100
                - (missing_percentage * 0.5)
                - (duplicate_percentage * 0.5)
            )
        )
    )

    results = {
        "row_count": row_count,
        "column_count": column_count,
        "missing_values": {
            col: int(count)
            for col, count in missing_counts.items()
        },
        "missing_percentage": float(missing_percentage),
        "duplicate_count": duplicate_count,
        "duplicate_percentage": float(duplicate_percentage),
        "unique_counts": unique_counts,
        "class_distribution": class_distribution,
        "class_imbalance_ratio": class_imbalance_ratio,
        "quality_score": quality_score
    }

    # Save validation results
    validation_id = database.add_record(
        "validations",
        {
            "dataset_id": dataset_id,
            "quality_score": quality_score,
            "results": results
        }
    )

    results["validation_id"] = validation_id

    return results


def get_validation_results(validation_id):
    """Retrieve a previous validation result."""

    return database.get_record("validations", validation_id)


def get_dataset_validations(dataset_id):
    """Retrieve all validations associated with a dataset."""

    return [
        record
        for record in database.get_all_records("validations")
        if record["dataset_id"] == dataset_id
    ]
