CREATE FUNCTION add_dataset(dataset_name TEXT, source TEXT, file_path TEXT)
RETURNS INTEGER AS $$
    INSERT INTO dataset
        (dataset_name, dataset_source, file_path)
    VALUES
        ($1, $2, $3)
    RETURNING dataset_id;
$$ LANGUAGE SQL

CREATE FUNCTION get_dataset(dataset_id INTEGER)
RETURNS RECORD AS $$
    SELECT *
    FROM dataset_validation
    WHERE dataset_id = $1
    ORDER BY added_at DESC;
$$ LANGUAGE SQL

CREATE FUNCTION get_all_datasets()
RETURNS TABLE(dataset_id INTEGER, dataset_name TEXT, dataset_source TEXT,
                file_path TEXT, added_at TIMESTAMP)
AS $$
    SELECT *
    FROM dataset
    ORDER BY added_at DESC;
$$ LANGUAGE SQL

CREATE FUNCTION delete_dataset(dataset_id INTEGER)
RETURNS VOID AS $$ -- could also use a procedure, but that has additional implications
    DELETE FROM dataset
    WHERE dataset_id = $1;
$$ LANGUAGE SQL

CREATE FUNCTION get_validation(dataset_id INTEGER)
RETURNS RECORD AS $$
    SELECT *
    FROM dataset_validation
    WHERE validation_id = $1;
$$ LANGUAGE SQL

CREATE FUNCTION save_validation(dataset_id INTEGER, quality_score NUMERIC, validation_results JSON)
RETURNS INTEGER AS $$
    INSERT INTO dataset_validation
        (dataset_id, quality_score, validation_results)
    VALUES
        ($1, $2,
            CAST($2 AS JSONB))
    RETURNING validation_id;
$$ LANGUAGE SQL

CREATE FUNCTION add_model(model_type TEXT, hyperparameters JSON)
RETURNS INTEGER AS $$
    INSERT INTO model
        (model_type, hyperparameters)
    VALUES
        ($1, CAST($2 AS JSONB))
    RETURNING model_id;
$$ LANGUAGE SQL

-- not sure this needs to exist? Could just update once at the end, not sure when we care it's running?
CREATE FUNCTION begin_training_run(model_id INTEGER, dataset_id INTEGER)
RETURNS INTEGER AS $$
    INSERT INTO training_run
        (model_id, dataset_id, run_status)
    VALUES
        ($1, $2, 'running')
    RETURNING run_id;
$$ LANGUAGE SQL

CREATE FUNCTION complete_training_run(run_id INTEGER, run_acc REAL, run_prec REAL, run_rec REAL,
                                        run_f1 REAL, run_fpr REAL, run_res JSON)
RETURNS VOID AS $$ -- could also use a procedure, but that has additional implications
    UPDATE training_run
    SET
        run_status = 'completed',
        run_accuracy = $2
        run_precision = $3,
        run_recall = $4,
        run_f1_score = $5,
        run_false_positive_rate = $6,
        run_results = CAST($7 AS JSONB)
    WHERE run_id = $1;
$$ LANGUAGE SQL

CREATE FUNCTION complete_training_run(run_id INTEGER, run_res JSON)
RETURNS VOID AS $$
    UPDATE training_run
    SET
        status = 'failed',
        results = CAST($2 AS JSONB)
    WHERE run_id = $1
$$ LANGUAGE SQL

CREATE FUNCTION get_training_run(run_id INTEGER)
RETURNS RECORD AS $$
    SELECT *
    FROM training_run
    WHERE run_id = $1
$$ LANGUAGE SQL

CREATE FUNCTION get_training_runs(run_ids INTEGER[])
RETURNS TABLE(run_id INTEGER, model_id INTEGER, model_type TEXT,
                dataset_id INTEGER, run_status TEXT, run_accuracy REAL,
                run_precision REAL, run_recall REAL, run_f1_score REAL,
                run_false_positive_rate REAL, run_at TIMESTAMP)
AS $$
    SELECT
        tr.run_id,
        tr.model_id,
        m.model_type,
        tr.dataset_id,
        tr.run_status,
        tr.run_accuracy,
        tr.run_precision,
        tr.run_recall,
        tr.run_f1_score,
        tr.run_false_positive_rate,
        tr.run_at
    FROM training_run tr
    JOIN model m
        ON tr.model_id = m.model_id
    WHERE tr.run_id = ANY($1)
    ORDER BY tr.run_at DESC;
$$ LANGUAGE SQL



-- other potential functions
/*
CREATE FUNCTION get_best_datasets (num_datasets INTEGER, max_size INTEGER default 2147483647, max_complexity INTEGER default 2147483647) -- defaults are max type values
RETURNS RECORD AS $$
	SELECT d.dataset_id, d.dataset_source, r.quality_score
	FROM dataset d, results r
	WHERE d.dataset_id = r.dataset_id
	AND d.row_count <= max_size
	AND d.column_count <= max_complexity
	ORDER BY r.quality_score
	LIMIT num_datasets;
$$ LANGUAGE SQL

CREATE FUNCTION get_best_models (num_models INTEGER, model_type TEXT)
RETURNS RECORD AS $$
	SELECT m.model_id, m.model_type, r.quality_score
	FROM model m, results r
	WHERE m.model_id = r.model_id
	AND m.model_type = $2
	ORDER BY r.quality_score
	LIMIT $1;
$$ LANGUAGE SQL

CREATE FUNCTION get_best_combination ()
RETURNS RECORD AS $$
	SELECT dataset_id, model_id, AVERAGE(quality_score)
	FROM results r
	GROUP BY dataset_id, model_id
$$ LANGUAGE SQL

CREATE FUNCTION new_training_run ()
RETURNS BOOLEAN AS $$
$$ LANGUAGE SQL
*/