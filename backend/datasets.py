
"""
Dataset registration and management.
"""

from pathlib import Path

import pandas as pd
from sqlalchemy import text

from backend.database import SessionLocal


def add_dataset(name, file_path, source=None):
    """
    Register a CSV dataset in PostgreSQL.

    The CSV remains on disk. PostgreSQL stores its metadata
    and the path to the file.
    """

    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are currently supported.")

    # Check that the CSV can be read before registering it.
    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Cannot register an empty dataset.")

    with SessionLocal.begin() as session:
        result = session.execute(
            text("""
                INSERT INTO dataset
                    (dataset_name, dataset_source, file_path)
                VALUES
                    (:name, :source, :file_path)
                RETURNING dataset_id
            """),
            {
                "name": name,
                "source": source or "Unknown",
                "file_path": str(path)
            }
        )

        dataset_id = result.scalar_one()

    return dataset_id


def get_dataset(dataset_id):
    """
    Retrieve a registered dataset as a Pandas DataFrame.
    """

    info = get_dataset_info(dataset_id)

    if info is None:
        raise ValueError(f"Dataset {dataset_id} does not exist.")

    path = Path(info["file_path"])

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file no longer exists: {path}"
        )

    return pd.read_csv(path)


def get_dataset_info(dataset_id):
    """
    Retrieve metadata for one registered dataset.
    """

    with SessionLocal() as session:
        result = session.execute(
            text("""
                SELECT *
                FROM dataset
                WHERE dataset_id = :dataset_id
            """),
            {"dataset_id": dataset_id}
        )

        row = result.mappings().first()

    return dict(row) if row else None


def get_all_datasets():
    """
    Retrieve metadata for all registered datasets.
    """

    with SessionLocal() as session:
        result = session.execute(
            text("""
                SELECT *
                FROM dataset
                ORDER BY created_at DESC
            """)
        )

        return [dict(row) for row in result.mappings().all()]


def delete_dataset(dataset_id):
    """
    Delete a dataset's database record.

    This does not delete the actual CSV file.
    """

    with SessionLocal.begin() as session:
        result = session.execute(
            text("""
                DELETE FROM dataset
                WHERE dataset_id = :dataset_id
            """),
            {"dataset_id": dataset_id}
        )

        return result.rowcount > 0
