
"""
Dataset registration and management.
"""

from pathlib import Path

import pandas as pd
from sqlalchemy import text

from backend.database import SessionLocal, PROJECT_ROOT


# get_dataset() in functions.sql returns a bare RECORD, so PostgreSQL needs
# the column list spelled out when it is called in a FROM clause.
_DATASET_COLUMNS = (
    "dataset_id integer, dataset_name text, dataset_source text, "
    "file_path text, added_at timestamp"
)


def _to_stored_path(path):
    """
    Store paths relative to the project root when possible, so the
    database still works on another machine.
    """

    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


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
            text("SELECT add_dataset(:name, :source, :file_path)"),
            {
                "name": name,
                "source": source or "Unknown",
                "file_path": _to_stored_path(path)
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

    # Relative paths are resolved against the project root;
    # absolute paths are left unchanged.
    path = PROJECT_ROOT / info["file_path"]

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
            text(
                "SELECT * FROM get_dataset(:dataset_id) "
                f"AS t({_DATASET_COLUMNS})"
            ),
            {"dataset_id": dataset_id}
        )

        row = result.mappings().first()

    # A RECORD-returning function yields one all-NULL row when nothing matches.
    if row is None or row["dataset_id"] is None:
        return None

    return dict(row)


def get_all_datasets():
    """
    Retrieve metadata for all registered datasets.
    """

    with SessionLocal() as session:
        result = session.execute(
            text("SELECT * FROM get_all_datasets()")
        )

        return [dict(row) for row in result.mappings().all()]


def delete_dataset(dataset_id):
    """
    Delete a dataset's database record, along with its validation
    records and training runs.

    This does not delete the actual CSV file. Returns True if a
    dataset was deleted.
    """

    if get_dataset_info(dataset_id) is None:
        return False

    with SessionLocal.begin() as session:
        # The schema has no ON DELETE CASCADE, so remove the child rows
        # first, in the same transaction as the dataset delete.
        session.execute(
            text("DELETE FROM training_run WHERE dataset_id = :dataset_id"),
            {"dataset_id": dataset_id}
        )
        session.execute(
            text("DELETE FROM dataset_validation WHERE dataset_id = :dataset_id"),
            {"dataset_id": dataset_id}
        )
        session.execute(
            text("SELECT delete_dataset(:dataset_id)"),
            {"dataset_id": dataset_id}
        )

    return True