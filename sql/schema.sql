-- This is just a kinda updated schema that makes it so postgre automatically 
-- makes a id for each entry & adds on a bit to what we had before. 

-- Dataset metadata
CREATE TABLE dataset (
    dataset_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_name TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    file_path TEXT NOT NULL,
    added_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Model configurations
CREATE TABLE model (
    model_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_type TEXT NOT NULL,
    hyperparameters JSONB NOT NULL DEFAULT '{}'::JSONB,
    added_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Results of validating a dataset
-- A dataset can have multiple validation records over time.
CREATE TABLE dataset_validation (
    validation_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_id INTEGER NOT NULL,
    quality_score NUMERIC(5,2) NOT NULL,
    validation_results JSONB NOT NULL,
    validated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_validation_dataset
        FOREIGN KEY (dataset_id)
        REFERENCES dataset(dataset_id),

    CONSTRAINT valid_quality_score
        CHECK (quality_score >= 0 AND quality_score <= 100)
);

-- Individual model training executions
CREATE TABLE training_run (
    run_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id INTEGER NOT NULL,
    dataset_id INTEGER NOT NULL,

    run_status TEXT NOT NULL DEFAULT 'pending',

    run_false_positive_rate REAL,
    run_accuracy REAL,
    run_precision REAL,
    run_recall REAL,
    run_f1_score REAL,

    run_results JSONB,
    run_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_run_model
        FOREIGN KEY (model_id)
        REFERENCES model(model_id),

    CONSTRAINT fk_run_dataset
        FOREIGN KEY (dataset_id)
        REFERENCES dataset(dataset_id),

    CONSTRAINT valid_run_status
        CHECK (status IN ('pending', 'running', 'completed', 'failed')),

    CONSTRAINT valid_metrics
        CHECK (
            (false_positive_rate IS NULL OR
                false_positive_rate BETWEEN 0 AND 1)
            AND
            (accuracy IS NULL OR accuracy BETWEEN 0 AND 1)
            AND
            (precision IS NULL OR precision BETWEEN 0 AND 1)
            AND
            (recall IS NULL OR recall BETWEEN 0 AND 1)
            AND
            (f1_score IS NULL OR f1_score BETWEEN 0 AND 1)
        )
);

-- Maybe some indexes to use 
-- CREATE INDEX idx_validation_dataset
--     ON dataset_validation(dataset_id);

-- CREATE INDEX idx_run_model
--     ON training_run(model_id);

-- CREATE INDEX idx_run_dataset
--     ON training_run(dataset_id);

-- CREATE INDEX idx_run_created_at
--     ON training_run(created_at);
