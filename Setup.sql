CREATE TABLE dataset (
	dataset_id INTEGER NOT NULL PRIMARY KEY,
	dataset_source TEXT NOT NULL,
	quality INTEGER -- default null until evaluated
);

CREATE TABLE model (
	model_id INTEGER PRIMARY KEY,
	model_type TEXT NOT NULL, -- no constraint check for specific allowed types
	quality INTEGER -- default null until evaluated
	-- if hyperparameters included, primary key should be composite
);

CREATE TABLE training_run (
	run_id INTEGER PRIMARY KEY,
	model_id INTEGER NOT NULL,
	dataset_id INTEGER NOT NULL,
	run_false_positive_rate real NOT NULL, -- could be numeric, trade-off more and variable space for precision,
	run_accuracy real NOT NULL,
	run_precision real NOT NULL,
	results JSONB NOT NULL,
	FOREIGN KEY (model_id) REFERENCES model(model_id),
	FOREIGN KEY (dataset_id) REFERENCES dataset(dataset_id),
	CONSTRAINT valid_rates CHECK (
		run_false_positive_rate >= 0 AND run_false_positive_rate <= 1 AND
		run_accuracy >= 0 AND run_accuracy <= 1 AND
		run_precision >= 0 AND run_precision <= 1)
);

-- Likely indexes to be able to efficiently group runs to evaluate qualities
-- CREATE INDEX idx_run_by_model ON training_run(model_id);
-- CREATE INDEX idx_run_by_dataset ON training_run(dataset_id);