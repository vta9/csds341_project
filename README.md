# AI Model & Dataset Management System

## Overview

This project is a data management system for machine learning applications. It provides functionality for uploading and managing datasets, evaluating dataset quality, training machine learning models, and assessing model performance.

The system uses PostgreSQL as its central data store, with a Python backend handling dataset processing, validation, model training, and evaluation. A Jupyter Notebook serves as the primary user interface, allowing users to interact with the system without requiring a separate web application.

### Core Features

- **Dataset Management:** Add datasets to the system and manage their metadata.
- **Dataset Validation:** Evaluate dataset quality using checks for missing values, duplicate records, class imbalance, and other data-quality issues.
- **Model Training:** Train machine learning models using registered datasets and configurable algorithms.
- **Model Evaluation:** Evaluate trained models using performance metrics such as accuracy, precision, recall, F1 score, and false positive rate.
- **Results Management:** Store and retrieve dataset validation results and model training results for comparison and analysis.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Backend implementation and ML operations |
| PostgreSQL | Relational database and data management |
| Jupyter Notebook | User interface and system interaction |
| Pandas | Dataset processing and manipulation |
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
│
└── requirements.txt
```

### Directory and File Descriptions

**`demo.ipynb`**

The primary user interface. Provides an interactive environment for adding datasets, performing validation, training models, and viewing evaluation results.

**`backend/`**

Contains the Python modules responsible for the application's core functionality.

- `database.py`: Establishes the PostgreSQL connection and provides database interaction utilities.
- `datasets.py`: Handles dataset registration, retrieval, and management.
- `validation.py`: Implements dataset quality checks and stores validation results.
- `training.py`: Handles model configuration, training, and training-run management.
- `evaluation.py`: Calculates model performance metrics and retrieves evaluation results.

**`data/uploaded_datasets/`**

Stores uploaded dataset files. Dataset metadata and associated validation results are maintained in PostgreSQL.

**`sql/schema.sql`**

Contains the SQL statements required to initialize the PostgreSQL database. 

**`sql/indexes.sql`**

Contains the SQL index statements required to initialize the PostgreSQL database. 

**`sql/functions.sql`**

Contains the key 5-10 SQL queries to initialize the PostgreSQL database.

**`requirements.txt`**

Lists the Python dependencies required to run the application.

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

Windows:
```bash
venv\Scripts\activate
```

Linux / macOS:
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure PostgreSQL

Ensure PostgreSQL is installed and running.

Create a database for the project:

```bash
createdb -h localhost -p 5432 -U your_username ml_quality_db
```

Configure the database connection parameters in your own `.env` file. Make a copy of the env-example. 

Example configuration:

```text
DB_HOST=localhost
DB_PORT=5432
DB_NAME=ml_quality_db
DB_USER=your_username
DB_PASSWORD=your_password
```

### 5. Initialize the Database

Execute the SQL initialization script:

```bash
psql -U your_username -d ml_quality_db -f sql/schema.sql -f sql/indexes.sql -f sql/functions.sql -f sql/assign_role.sql
```

This creates the tables, relationships, constraints, and indexes required by the application.

### 6. Launch the Application

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open `notebook.ipynb` and execute its cells to interact with the system.

## Usage

The application is designed around four primary workflows.

### 1. Add a Dataset

Register a dataset with the system by providing its source and associated metadata. Dataset files are stored locally, while their metadata is recorded in PostgreSQL.

### 2. Validate a Dataset

Select a registered dataset and execute data-quality checks. Validation results are stored in the database and can be retrieved for subsequent analysis.

### 3. Train a Model

Select a dataset and machine learning algorithm, configure the training parameters, and initiate a training run. Training-run information is recorded in PostgreSQL.

### 4. Evaluate Model Performance

Retrieve the results of a completed training run. The system reports relevant performance metrics, including:

- Accuracy
- Precision
- Recall
- F1 Score
- False Positive Rate

Results are stored in PostgreSQL to support comparisons between models and datasets.

## Database Design

PostgreSQL serves as the central data-management component. The database maintains the relationships between datasets, models, validation results, and training runs.

The primary relations include:

| Table | Description |
|---|---|
| `dataset` | Stores registered dataset information |
| `model` | Stores machine learning model types and configurations |
| `training_run` | Records individual model training runs and their evaluation results |
| `dataset_validation` | Stores dataset quality evaluations |

The schema uses primary keys, foreign keys, integrity constraints, and workload-driven indexes to maintain data consistency and support efficient queries.

## Evaluation

The system's database design and performance will be evaluated using representative SQL workloads.

Evaluation will include:

- Measuring query execution times.
- Examining query execution plans using PostgreSQL `EXPLAIN ANALYZE`.
- Comparing query performance before and after indexing.
- Evaluating the effectiveness of indexing decisions.
- Analyzing relationships between dataset quality and model performance.

## Team Contributions
Vincent Ave'Lallemant: Python Backend Development and Connection

Joshua Kunnappilly: Postgres Schema and Function Setup

Peyten Hargraves: Notebook UI and Database Indexing
