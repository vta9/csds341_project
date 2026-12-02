
"""
Create and train models 
"""

import json

import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sqlalchemy import text

from backend.database import SessionLocal
from backend.datasets import get_dataset
from backend.evaluation import evaluate_predictions


# Holds fitted model objects while the notebook kernel is running.
_fitted_models = {}


def _build_pipeline(model_type, hyperparameters, X):
    """
    Construct a preprocessing and model-training pipeline.
    """

    numeric_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessing = ColumnTransformer(transformers)

    if model_type == "logistic_regression":
        classifier = LogisticRegression(
            **{"max_iter": 1000, **hyperparameters}
        )

    elif model_type == "random_forest":
        classifier = RandomForestClassifier(
            random_state=42,
            **hyperparameters
        )

    else:
        raise ValueError(
            f"Unsupported model type: {model_type}"
        )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])


def train_model(
    dataset_id,
    target_column,
    model_type="random_forest",
    test_size=0.2,
    random_state=42,
    hyperparameters=None,
    positive_label=None
):
    """
    Train a classification model using a registered dataset.

    The model configuration and training results are stored
    in PostgreSQL. The fitted model remains in memory.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    hyperparameters = hyperparameters or {}

    # Retrieve dataset
    df = get_dataset(dataset_id)

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    if y.isnull().any():
        raise ValueError(
            "The target column contains missing values. "
            "Handle these before training."
        )

    if X.shape[1] == 0:
        raise ValueError("Dataset has no feature columns.")

    if y.nunique() < 2:
        raise ValueError(
            "Classification requires at least two target classes."
        )

    # Check the positive label up front, so a bad argument does not
    # leave a failed run behind in the database.
    all_classes = list(np.unique(y))

    if len(all_classes) == 2:
        if positive_label is not None and positive_label not in all_classes:
            raise ValueError(
                f"Positive label {positive_label!r} is invalid. "
                f"Available classes: {all_classes}"
            )
    elif positive_label is not None:
        raise ValueError(
            "positive_label should only be specified for "
            "binary classification. "
            f"This dataset has {len(all_classes)} classes: {all_classes}"
        )

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Create the model pipeline
    pipeline = _build_pipeline(
        model_type,
        hyperparameters,
        X
    )

    # Store model configuration and create a training run
    with SessionLocal.begin() as session:

        model_result = session.execute(
            text("SELECT add_or_get_model(:model_type, :hyperparameters)"),
            {
                "model_type": model_type,
                "hyperparameters": json.dumps(hyperparameters)
            }
        )

        model_id = model_result.scalar_one()

        run_result = session.execute(
            text("SELECT begin_training_run(:model_id, :dataset_id)"),
            {
                "model_id": model_id,
                "dataset_id": dataset_id
            }
        )

        run_id = run_result.scalar_one()

    try:
        # Train the model
        pipeline.fit(X_train, y_train)

        # Generate predictions
        predictions = pipeline.predict(X_test)


        # Get the classes learned by the classifier.
        classes = pipeline.named_steps["classifier"].classes_

        if len(classes) == 2:
            # Binary classification
            if positive_label is None:
                positive_label = classes[-1]

            if positive_label not in classes:
                raise ValueError(
                    f"Positive label {positive_label!r} is invalid. "
                    f"Available classes: {list(classes)}"
                )

            # Extract probabilities for the designated positive class.
            positive_index = list(classes).index(positive_label)

            probabilities = pipeline.predict_proba(X_test)[
                :, positive_index
            ]

        else:
            # Multiclass classification
            if positive_label is not None:
                raise ValueError(
                    "positive_label should only be specified for "
                    "binary classification. "
                    f"This model has {len(classes)} classes: {list(classes)}"
                )

            positive_label = None
            probabilities = None

        # Calculate performance metrics.
        metrics = evaluate_predictions(
            y_test,
            predictions,
            y_score=probabilities,
            positive_label=positive_label
        )

        
        # Include training configuration in stored results
        
        if len(classes) == 2:
            results = {
                "binary_metrics": {
                    "positive_label": str(positive_label),
                    "false_positive_rate": metrics["false_positive_rate"],
                    "roc_auc": metrics["roc_auc"]
                },
                "target_column": target_column,
                "confusion_matrix": metrics["confusion_matrix"],
                "test_size": test_size,
                "random_state": random_state,
                "training_samples": int(len(X_train)),
                "testing_samples": int(len(X_test))
            }
        else:
            results = {
                "target_column": target_column,
                "confusion_matrix": metrics["confusion_matrix"],
                "test_size": test_size,
                "random_state": random_state,
                "training_samples": int(len(X_train)),
                "testing_samples": int(len(X_test))
            }

        # Save evaluation results in PostgreSQL
        with SessionLocal.begin() as session:
            session.execute(
                text("SELECT complete_training_run(:run_id, :accuracy, :precision, :recall, :f1_score, :results)"),
                {
                    "run_id": run_id,
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "results": json.dumps(results)
                }
            )

        # Keep fitted model available in this notebook session
        _fitted_models[run_id] = pipeline

        return {
            "run_id": run_id,
            "model_id": model_id,
            "dataset_id": dataset_id,
            "model_type": model_type,
            "status": "completed",
            "metrics": metrics
        }

    except Exception as error:
        # Record the failure before propagating the error
        with SessionLocal.begin() as session:
            session.execute(
                # The 2-argument overload of complete_training_run marks
                # the run as failed.
                text("SELECT complete_training_run(:run_id, :results)"),
                {
                    "run_id": run_id,
                    "results": json.dumps({
                        "error": str(error)
                    })
                }
            )

        raise


def get_trained_model(run_id):
    """
    Retrieve a fitted model from the current Python session.
    """

    if run_id not in _fitted_models:
        raise ValueError(
            f"Trained model {run_id} is not available in memory. "
            "It may have been lost after restarting the kernel."
        )

    return _fitted_models[run_id]