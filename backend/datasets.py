
"""
Dataset registration and management.
"""

from pathlib import Path

import pandas as pd

from backend import database


def add_dataset(name, file_path, source=None):
    """
    Register a CSV dataset.

    Args:
        name: Dataset name.
        file_path: Location of the CSV file.
        source: Original source of the dataset.

    Returns:
        ID assigned to the dataset.
    """

    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV datasets are currently supported.")

    # Verify that the CSV can be loaded.
    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    record = {
        "name": name,
        "file_path": str(path),
        "source": source or str(path),
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": df.columns.tolist()
    }

    dataset_id = database.add_record("datasets", record)

    print(f"Dataset registered successfully. ID: {dataset_id}")

    return dataset_id


def get_dataset(dataset_id):
    """Load a registered dataset into a Pandas DataFrame."""

    record = database.get_record("datasets", dataset_id)

    if record is None:
        raise ValueError(f"Dataset {dataset_id} does not exist.")

    return pd.read_csv(record["file_path"])


def get_dataset_info(dataset_id):
    """Retrieve dataset metadata."""

    record = database.get_record("datasets", dataset_id)

    if record is None:
        raise ValueError(f"Dataset {dataset_id} does not exist.")

    return record


def get_all_datasets():
    """Retrieve metadata for all registered datasets."""

    return database.get_all_records("datasets")
