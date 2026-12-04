--DATASET INDEXES

--Validation records for a particular dataset
CREATE INDEX idx_validation_dataset
    ON dataset_validation(dataset_id);

-- Datasets by quality score, to support get_best_perfomring_datasets
CREATE INDEX idx_validation_quality
ON dataset_validation (quality_score DESC);

--Retrieve datasets in chronological order
/*
CREATE INDEX idx_dataset_added_at
    ON dataset(added_at DESC);
*/

--TRAINING RUN INDEXES

--Retrieve training runs associated with a particular model
CREATE INDEX idx_run_model
    ON training_run(model_id);

--Retrieve training runs associated with a particular dataset
CREATE INDEX idx_run_dataset
    ON training_run(dataset_id);

CREATE INDEX idx_run_combo
    ON training_run(dataset_id, model_id)

/* Usually retrieving runs by performance, not date
--Retrieve recent training runs
CREATE INDEX idx_run_at
    ON training_run(run_at DESC);

--Retrieve training runs by dataset and order them by date
CREATE INDEX idx_run_dataset_date
    ON training_run(dataset_id, run_at DESC);

--Retrieve training runs by model and order them by date
CREATE INDEX idx_run_model_date
    ON training_run(model_id, run_at DESC);
*/

--Retrieve training runs with a particular status
/* Highly Unselective (almost all will be complete, and that's the usual query)
CREATE INDEX idx_run_status
    ON training_run(status);
*/

--MODEL INDEXES

--Retrieve models by model type
/*
CREATE INDEX idx_model_type
    ON model(model_type);
*/