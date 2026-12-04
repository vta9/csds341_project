# AI Model & Dataset Management System

## Overview

This project is a data management system for machine learning applications. It provides functionality for uploading and managing datasets, evaluating dataset quality, training machine learning models, and assessing model performance.

The system uses PostgreSQL as its central data store, with a Python backend handling dataset processing, validation, model training, and evaluation. A Jupyter Notebook serves as the primary user interface, allowing users to interact with the system without requiring a separate web application.

### Core Features

- **Dataset management:** register a CSV dataset (only its relative file path and metadata are stored in the database), re-register it to update it, list datasets, and delete them with their validations and training runs.
- **Dataset validation:** measure missing values, duplicate rows, unique values per column and (given a target column) class distribution and imbalance ratio. Each validation is stored with a quality score, and a dataset keeps a history of validations.
- **Model training:** train a `random_forest` or `logistic_regression` classifier on a registered dataset with configurable hyperparameters, test split and random seed. Missing values are imputed, numeric columns scaled and categorical columns one-hot encoded.
- **Model evaluation:** for each run, store accuracy, precision, recall and F1. Binary problems also record false positive rate and ROC AUC, and all runs record the confusion matrix. Detailed metrics are kept in the run's JSON `results` field.
- **Ranking and comparison:** rank model configurations, dataset/model combinations and datasets by a weighted performance score, rank datasets by validation quality, and compare chosen runs side by side.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Backend implementation and ML operations |
| PostgreSQL | Relational database and data management |
| Jupyter Notebook | User interface and system interaction |
| Pandas / NumPy | Dataset processing and manipulation |
| Scikit-learn | Model training and evaluation |
| SQLAlchemy | PostgreSQL connectivity |

## Project Structure

```text
project/
│
├── demo.ipynb
│
├── backend/
│   ├── database.py
│   ├── datasets.py
│   ├── validation.py
│   ├── training.py
│   └── evaluation.py
│
├── data/
│   └── uploaded_datasets/
│
├── sql/
│   └── schema.sql
│   └── indexes.sql
│   └── functions.sql
│   └── synth_data.sql
│   └── assign_role.sql
│
└── requirements.txt
```

### Directory and File Descriptions

**`demo.ipynb`**

The primary user interface. Provides an interactive environment for adding datasets, performing validation, training models, and viewing evaluation results.

**`backend/`**

Contains the Python modules responsible for the application's core functionality.

- `database.py`: loads `.env`, builds the PostgreSQL connection and provides `SessionLocal`.
- `datasets.py`: registers (`add_dataset`), reads (`get_dataset`, `get_dataset_info`, `get_all_datasets`) and deletes (`delete_dataset`) datasets. Stores paths relative to the project root.
- `validation.py`: `validate_dataset` computes the quality checks and saves a validation record; `get_validation_results` and `get_dataset_validations` retrieve them.
- `training.py`: `train_model` builds the preprocessing and model pipeline, trains and evaluates it, and records the model configuration and the run (including failed runs). `get_trained_model` returns the fitted model of a run.
- `evaluation.py`: `evaluate_predictions` computes metrics; `get_model_metrics` and `compare_training_runs` retrieve stored runs; `get_best_models`, `get_best_combinations`, `get_best_performing_datasets` and `get_highest_quality_datasets` return rankings as DataFrames.

**`data/uploaded_datasets/`**

Stores uploaded dataset files. Dataset metadata and associated validation results are maintained in PostgreSQL.

**`data/uploaded_datasets/`**: dataset CSV files. The database stores their paths and metadata, not their contents.
 
**`sql/schema.sql`**: tables, keys, constraints and checks.
 
**`sql/indexes.sql`**: indexes chosen from the query workload (see Evaluation).
 
**`sql/functions.sql`**: the stored SQL functions the backend calls: dataset and validation add/get/delete, model and training-run recording, and the ranking queries.

**`sql/synth_data.sql`**: synthetic generation of data (see Evaluation).

**sql/assign_role.sql:** Configures database permissions and creates the `base_user` role. It grants access to the public schema and its tables while restricting UPDATE permissions on the model table to preserve model configuration immutability.
 
**`requirements.txt`**: Python dependencies (SQLAlchemy, psycopg2-binary, python-dotenv, pandas, numpy, scikit-learn, jupyter).

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### 2. Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure PostgreSQL

Ensure PostgreSQL is installed and running. Create a database for the project:

```bash
createdb -h localhost -p 5432 -U your_username ml_quality_db
```

Create a `.env` file in the project root by copying `env-example`:

```bash
# Windows
copy env-example .env

# Linux / macOS
cp env-example .env
```

Configure the database connection parameters in `.env`:

```text
DB_HOST=localhost
DB_PORT=5432
DB_NAME=ml_quality_db
DB_USER=your_username
DB_PASSWORD=your_password
```

### 5. Initialize the Database

Execute the SQL initialization scripts:

```bash
psql -U your_username -d ml_quality_db \
  -f sql/schema.sql \
  -f sql/indexes.sql \
  -f sql/functions.sql \
  -f sql/assign_role.sql
```

This creates the tables, relationships, constraints, indexes, and SQL functions required by the application.

If applicable, execute any additional role or permission configuration scripts required by your PostgreSQL setup.

**Optional: Generate Synthetic Evaluation Data**

To populate the database with synthetic records for the performance evaluation:

```bash
psql -U your_username -d ml_quality_db -f sql/synth_data.sql
```

### 6. Launch the Application

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open `demo.ipynb` and execute its cells to interact with the system.
### 1. Add a Dataset
 
`add_dataset(name, file_path, source=None)` records the dataset's name, source and relative file path. Adding a path that is already registered updates that record instead of creating a duplicate.
 
### 2. Validate a Dataset
 
`validate_dataset(dataset_id, target_column=None)` loads the file and measures:
 
- missing values (total, per column, percentage of all cells),
- duplicate rows (count and percentage),
- unique values per column,
- with a target column: class distribution and imbalance ratio (largest class / smallest class).
 
The quality score is `100 - 0.5 × missing% - 0.5 × duplicate%`, limited to 0–100. Class imbalance is reported but does not change the score. The score is advisory: nothing blocks training on a low-scoring dataset, so the user decides. Validations accumulate, so a dataset has a history.
 
### 3. Train a Model
 
`train_model(dataset_id, target_column, model_type, test_size, random_state, hyperparameters, positive_label)` trains a classifier and records the model configuration (type and hyperparameters, shared between runs that use the same configuration) and the training run. If training fails, the run is stored with a failed status. `positive_label` selects the positive class for binary problems.
 
### 4. Evaluate and Compare Models
 
`get_model_metrics(run_id)` retrieves one run. `compare_training_runs(run_ids)` compares several. Stored metrics include:
 
- Accuracy
- Precision
- Recall
- F1 score
- False positive rate (binary problems, stored in the results JSON)
- ROC AUC (binary problems, when scores are available)
- Confusion matrix
 
### 5. Rank Models and Datasets
 
The ranking functions use a weighted score over the stored metrics; the weights are adjustable.
 
- `get_best_models(num_models, model_type=None, ...)`: best model configurations, optionally for one model type.
- `get_best_combinations(num_combos, ...)`: best dataset/model pairs.
- `get_best_performing_datasets(num_datasets, ...)`: datasets on which models perform best.
- `get_highest_quality_datasets(num_datasets)`: datasets with the highest validation quality scores.
 
## Database Design
 
| Table | Description |
|---|---|
| `dataset` | Registered datasets: name, source, unique relative file path, time added |
| `model` | Model configurations: type and hyperparameters (JSONB), unique per combination |
| `training_run` | One row per run: model, dataset, status, metrics, JSON results, time of run |
| `dataset_validation` | Validation history per dataset: quality score, JSON results, time validated |
 
Keys and constraints: primary keys on every table; unique constraints on dataset file path and on model type plus hyperparameters; foreign keys from `training_run` to `model` and `dataset`, and from `dataset_validation` to `dataset` (deleting a dataset also deletes its validations and runs); checks on run status and on metric ranges.
 
Query logic is implemented as SQL functions in `sql/functions.sql`, which the Python backend calls.

## Evaluation

The database design is evaluated with a query workload and PostgreSQL `EXPLAIN ANALYZE`.
 
- **Test data:** a script generates synthetic data at scale (2,000 datasets, 3,000 models, 1,000,000 training runs, 200,000 validations) using `generate_series`, so results are reproducible.
- **Method:** run a workload query without an index, add the index, run `ANALYZE`, and run it again, comparing plan shape, execution time and pages read.
- **Main result:** an index on `dataset_validation (quality_score DESC)` changed `get_highest_quality_datasets` from a sequential scan with a sort (91.4 ms) to an index scan (0.19 ms).

## Team Contributions
Vincent Ave'Lallemant: Python Backend Development and Connection

Joshua Kunnappilly: Postgres Schema and Function Setup

Peyten Hargraves: Notebook UI and Database Indexing
