CREATE FUNCTION get_dataset(dataset_id INTEGER)
RETURNS RECORD AS $$
    SELECT *
    FROM dataset_validation
    WHERE dataset_id = $1
    ORDER BY added_at DESC;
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