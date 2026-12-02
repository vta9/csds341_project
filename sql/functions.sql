CREATE OR REPLACE FUNCTION add_or_update_dataset(dataset_name TEXT, source TEXT, file_path TEXT)
RETURNS INTEGER AS $$
DECLARE
id INTEGER;
BEGIN
	IF NOT EXISTS( -- if no dataset at the given filepath
		SELECT 1 FROM dataset 
        WHERE dataset.file_path = $3
	) THEN
        INSERT INTO dataset -- add new dataset to database
            (dataset_name, dataset_source, file_path)
        VALUES
            ($1, $2, $3)
        RETURNING dataset_id INTO id;
	ELSE
		UPDATE dataset -- update dataset info for filepath
        SET dataset_name = $1, dataset_source = $2
        WHERE dataset.file_path = $3
        RETURNING dataset_id INTO id;
	END IF;
	RETURN id;
	/* Postgres also allows
	ON CONFLICT (file_path) DO UPDATE SET...
    RETURNING dataset_id
    -- but ON CONFLICT still increments identity column
	*/
END; $$ LANGUAGE PLPGSQL;

CREATE OR REPLACE FUNCTION get_dataset(dataset_id INTEGER)
RETURNS RECORD AS $$
    SELECT *
    FROM dataset
    WHERE dataset_id = $1
    ORDER BY added_at DESC;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_all_datasets()
RETURNS TABLE(dataset_id INTEGER, dataset_name TEXT, dataset_source TEXT,
                file_path TEXT, added_at TIMESTAMP)
AS $$
    SELECT *
    FROM dataset
    ORDER BY added_at DESC;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION delete_dataset(dataset_id INTEGER)
RETURNS VOID AS $$ -- could also use a procedure, but that has additional implications
    DELETE FROM dataset
    WHERE dataset_id = $1;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_validation(validation_id INTEGER)
RETURNS RECORD AS $$
    SELECT *
    FROM dataset_validation
    WHERE validation_id = $1;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_dataset_validations(dataset_id INTEGER)
RETURNS TABLE(validation_id INTEGER, dataset_id INTEGER, quality_score NUMERIC(5,2),
                results JSONB, validated_at TIMESTAMP)
AS $$
    SELECT * FROM dataset_validation
    WHERE dataset_id = $1
    ORDER BY validated_at DESC, validation_id DESC
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION save_validation(dataset_id INTEGER, quality_score NUMERIC, validation_results JSON)
RETURNS INTEGER AS $$
    INSERT INTO dataset_validation
        (dataset_id, quality_score, results)
    VALUES
        ($1, $2,
            CAST($3 AS JSONB))
    RETURNING validation_id;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION add_or_get_model(mod_type TEXT, hparams JSON)
RETURNS INTEGER AS $$
DECLARE
id INTEGER;
BEGIN
	IF NOT EXISTS(
		SELECT 1 FROM model 
		WHERE model_type = $1
		AND hyperparameters = CAST($2 AS JSONB)
	) THEN
		INSERT INTO model
			(model_type, hyperparameters)
		VALUES
			($1, CAST($2 AS JSONB))
		RETURNING model_id INTO id;
	ELSE
		SELECT model_id INTO id
		FROM model
		WHERE model_type = $1
		AND hyperparameters = CAST($2 AS JSONB);
	END IF;
	RETURN id;
	/* Postgres 19 onward allows
	ON CONFLICT (model_type, hyperparameters) DO SELECT
	RETURNING model_id;
	-- but ON CONFLICT still increments identity column for conflicting inserts
	*/
END; $$ LANGUAGE PLPGSQL;

-- not sure this needs to exist? Could just update once at the end, not sure when we care it's running?
CREATE OR REPLACE FUNCTION begin_training_run(model_id INTEGER, dataset_id INTEGER)
RETURNS INTEGER AS $$
    INSERT INTO training_run
        (model_id, dataset_id, status)
    VALUES
        ($1, $2, 'running')
    RETURNING run_id;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION complete_training_run(run_id INTEGER, acc DOUBLE PRECISION, prec DOUBLE PRECISION, rec DOUBLE PRECISION,
                                        run_f1 DOUBLE PRECISION, res JSON)
RETURNS VOID AS $$ -- could also use a procedure, but that has additional implications
    UPDATE training_run
    SET
        status = 'completed',
        accuracy = $2,
        precision = $3,
        recall = $4,
        f1_score = $5,
        results = CAST($6 AS JSONB)
    WHERE run_id = $1;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION complete_training_run(run_id INTEGER, run_res JSON)
RETURNS VOID AS $$
    UPDATE training_run
    SET
        status = 'failed',
        results = CAST($2 AS JSONB)
    WHERE run_id = $1
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_training_run(run_id INTEGER)
RETURNS RECORD AS $$
    SELECT *
    FROM training_run
    WHERE run_id = $1
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_training_runs(run_ids INTEGER[])
RETURNS TABLE(run_id INTEGER, model_id INTEGER, model_type TEXT,
                dataset_id INTEGER, status TEXT, acc DOUBLE PRECISION,
                prec DOUBLE PRECISION, recall DOUBLE PRECISION, f1 DOUBLE PRECISION,
                results JSONB, run_at TIMESTAMP)
AS $$
    SELECT
        tr.run_id,
        tr.model_id,
        m.model_type,
        tr.dataset_id,
        tr.status,
        tr.accuracy,
        tr.precision,
        tr.recall,
        tr.f1_score,
        tr.results,
        tr.run_at
    FROM training_run tr
    JOIN model m
        ON tr.model_id = m.model_id
    WHERE tr.run_id = ANY($1)
    ORDER BY tr.run_at DESC;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_best_models (num_models INTEGER,
                            fpr_weight DOUBLE PRECISION default 1.0, acc_weight DOUBLE PRECISION default 1.0,
                            prec_weight DOUBLE PRECISION default 0.0, rec_weight DOUBLE PRECISION default 0.0,
                            f1_weight DOUBLE PRECISION default 1.0)
RETURNS TABLE(model_id INTEGER, model_type TEXT, hyperparameters JSONB, performance_score NUMERIC)
AS $$
	SELECT m.model_id, m.model_type, m.hyperparameters,
        AVG(
            (r.accuracy*acc_weight + r.precision*prec_weight + r.recall*rec_weight + r.f1_score*f1_weight)
            /
            (acc_weight+prec_weight+rec_weight+f1_weight + COALESCE((r.results->'binary_metrics'->>'false_positive_rate')::DOUBLE PRECISION, 0)*fpr_weight )
        ) AS avg_performance_score
	FROM model m JOIN training_run r
	    ON m.model_id = r.model_id
    GROUP BY m.model_id
	ORDER BY avg_performance_score DESC
	LIMIT num_models;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_best_models (num_models INTEGER, mod_type TEXT,
                            fpr_weight DOUBLE PRECISION default 1.0, acc_weight DOUBLE PRECISION default 1.0,
                            prec_weight DOUBLE PRECISION default 0.0, rec_weight DOUBLE PRECISION default 0.0,
                            f1_weight DOUBLE PRECISION default 1.0)
RETURNS TABLE(model_id INTEGER, model_type TEXT, hyperparameters JSONB, performance_score NUMERIC)
AS $$
	SELECT m.model_id, m.model_type, m.hyperparameters,
        AVG(
            (r.accuracy*acc_weight + r.precision*prec_weight + r.recall*rec_weight + r.f1_score*f1_weight)
            /
            (acc_weight+prec_weight+rec_weight+f1_weight + COALESCE((r.results->'binary_metrics'->>'false_positive_rate')::DOUBLE PRECISION, 0)*fpr_weight )
        ) AS avg_performance_score
	FROM model m JOIN training_run r
	    ON m.model_id = r.model_id
	WHERE m.model_type = mod_type
    GROUP BY m.model_id
	ORDER BY avg_performance_score DESC
	LIMIT num_models;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_best_combinations (
    num_combos INTEGER,
    fpr_weight DOUBLE PRECISION DEFAULT 1.0,
    acc_weight DOUBLE PRECISION DEFAULT 1.0,
    prec_weight DOUBLE PRECISION DEFAULT 0.0,
    rec_weight DOUBLE PRECISION DEFAULT 0.0,
    f1_weight DOUBLE PRECISION DEFAULT 1.0
)
RETURNS TABLE(dataset_id INTEGER, model_id INTEGER, avg_performance_score DOUBLE PRECISION) AS $$
    SELECT
        dataset_id,
        model_id,
        AVG(
            (
                accuracy * acc_weight
                + precision * prec_weight
                + recall * rec_weight
                + f1_score * f1_weight
            )
            /
            NULLIF(
                acc_weight
                + prec_weight
                + rec_weight
                + f1_weight
                + COALESCE((results->'binary_metrics'->>'false_positive_rate')::DOUBLE PRECISION, 0) * fpr_weight,
                0
            )
        ) AS avg_performance_score
    FROM training_run
    WHERE status = 'completed'
      AND accuracy IS NOT NULL
      AND precision IS NOT NULL
      AND recall IS NOT NULL
      AND f1_score IS NOT NULL
    GROUP BY dataset_id, model_id
    ORDER BY avg_performance_score DESC
    LIMIT num_combos;
$$ LANGUAGE SQL;


-- currently unused functions
CREATE OR REPLACE FUNCTION get_highest_quality_datasets (num_datasets INTEGER)
RETURNS TABLE(dataset_id INTEGER, dataset_source TEXT, avg_performance_score NUMERIC)
AS $$
	SELECT d.dataset_id, d.dataset_source, v.quality_score
	FROM dataset d JOIN dataset_validation v
	    ON d.dataset_id = v.dataset_id
	ORDER BY v.quality_score DESC
	LIMIT num_datasets;
$$ LANGUAGE SQL;

CREATE OR REPLACE FUNCTION get_best_performing_datasets (
    num_datasets INTEGER,
    fpr_weight DOUBLE PRECISION DEFAULT 1.0,
    acc_weight DOUBLE PRECISION DEFAULT 1.0,
    prec_weight DOUBLE PRECISION DEFAULT 0.0,
    rec_weight DOUBLE PRECISION DEFAULT 0.0,
    f1_weight DOUBLE PRECISION DEFAULT 1.0
)
RETURNS TABLE(
    dataset_id INTEGER,
    dataset_source TEXT,
    avg_performance_score NUMERIC
)
AS $$
    SELECT
        d.dataset_id,
        d.dataset_source,
        AVG(
            (
                r.accuracy * acc_weight
                + r.precision * prec_weight
                + r.recall * rec_weight
                + r.f1_score * f1_weight
            )
            /
            NULLIF(
                acc_weight
                + prec_weight
                + rec_weight
                + f1_weight
                + COALESCE((r.results->'binary_metrics'->>'false_positive_rate')::DOUBLE PRECISION, 0) * fpr_weight,
                0
            )
        ) AS avg_performance_score
    FROM dataset d
    JOIN training_run r
        ON d.dataset_id = r.dataset_id
    WHERE r.status = 'completed'
      AND r.accuracy IS NOT NULL
      AND r.precision IS NOT NULL
      AND r.recall IS NOT NULL
      AND r.f1_score IS NOT NULL
    GROUP BY d.dataset_id, d.dataset_source
    ORDER BY avg_performance_score DESC
    LIMIT num_datasets;
$$ LANGUAGE SQL;
