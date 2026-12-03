
TRUNCATE TABLE
    training_run,
    dataset_validation,
    model,
    dataset
RESTART IDENTITY CASCADE;

-- Populate datasets 2k rows
INSERT INTO dataset (dataset_name, dataset_source, file_path, added_at)
SELECT
    'ds_' || g,
    'synthetic',
    'data/synthetic/ds_' || g || '.csv',
    now() - random() * interval '365 days'
FROM generate_series(1, 2000) g;

-- Populate models 3k rows
INSERT INTO model (model_type, hyperparameters)
SELECT
    (ARRAY['random_forest','logistic_regression',
           'gradient_boosting','svm'])[1 + (g % 4)],
    jsonb_build_object('config_id', g)
FROM generate_series(1, 3000) g;

-- Populate training runs 1M rows
INSERT INTO training_run (
    model_id, dataset_id, status, accuracy, precision,
    recall, f1_score, results, run_at
)
SELECT
    1 + floor(random() * 3000)::int,
    1 + floor(random() * 2000)::int,
    'completed',
    0.5 + random() * 0.5,
    0.5 + random() * 0.5,
    0.5 + random() * 0.5,
    0.5 + random() * 0.5,
    '{"note": "synthetic"}'::jsonb,
    now() - random() * interval '365 days'
FROM generate_series(1, 1000000);

-- Populate dataset validations 200k rows
INSERT INTO dataset_validation (
    dataset_id, quality_score, results, validated_at
)
SELECT
    1 + floor(random() * 2000)::int,
    round((random() * 100)::numeric, 2),
    '{"imbalance_ratio": 1.5}'::jsonb,
    now() - random() * interval '365 days'
FROM generate_series(1, 200000);

-- Verify row counts
SELECT 'dataset' AS table_name, count(*) FROM dataset
UNION ALL
SELECT 'model', count(*) FROM model
UNION ALL
SELECT 'training_run', count(*) FROM training_run
UNION ALL
SELECT 'dataset_validation', count(*) FROM dataset_validatio