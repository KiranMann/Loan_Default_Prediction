-- Create dataset for loan default prediction
CREATE SCHEMA IF NOT EXISTS `loandefaultprediction-kiran.loan_default_prediction`
OPTIONS (
  description = "Dataset for loan default prediction ML pipeline",
  location = "US"
);

-- Create table for loan predictions
CREATE OR REPLACE TABLE `loandefaultprediction-kiran.loan_default_prediction.loan_predictions` (
  loan_id STRING NOT NULL,
  person_age INT64,
  person_income FLOAT64,
  person_home_ownership STRING,
  person_emp_length FLOAT64,
  loan_intent STRING,
  loan_grade STRING,
  loan_amnt FLOAT64,
  loan_int_rate FLOAT64,
  loan_status INT64,
  loan_percent_income FLOAT64,
  cb_person_default_on_file STRING,
  cb_person_cred_hist_length INT64,
  default_prediction INT64,
  prediction_probability FLOAT64,
  model_version STRING,
  prediction_timestamp TIMESTAMP,
  data_ingestion_timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP(),
  feature_engineering_version STRING,
  data_source STRING
)
PARTITION BY DATE(data_ingestion_timestamp)
CLUSTER BY model_version, loan_grade
OPTIONS (
  description = "Table storing loan default predictions and features",
  labels = [("environment", "production"), ("team", "ml_engineering")]
);

-- Create table for model registry
CREATE OR REPLACE TABLE `loandefaultprediction-kiran.loan_default_prediction.model_registry` (
  model_id STRING NOT NULL,
  model_version STRING NOT NULL,
  model_type STRING NOT NULL,
  training_timestamp TIMESTAMP NOT NULL,
  deployment_timestamp TIMESTAMP,
  accuracy FLOAT64,
  f1_score FLOAT64,
  precision_score FLOAT64,
  recall FLOAT64,
  auc_score FLOAT64,
  hyperparameters STRING,
  feature_count INT64,
  training_data_size INT64,
  validation_data_size INT64,
  is_active BOOLEAN NOT NULL DEFAULT FALSE,
  model_artifact_uri STRING,
  created_by STRING,
  tags ARRAY<STRING>,
  model_description STRING,
  created_timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP()
)
CLUSTER BY model_type, is_active
OPTIONS (
  description = "Model registry tracking all trained models and their performance",
  labels = [("environment", "production"), ("team", "ml_engineering")]
);

-- Create table for model monitoring metrics
CREATE OR REPLACE TABLE `loandefaultprediction-kiran.loan_default_prediction.model_monitoring` (
  monitoring_id STRING NOT NULL,
  model_version STRING NOT NULL,
  metric_name STRING NOT NULL,
  metric_value FLOAT64,
  metric_timestamp TIMESTAMP NOT NULL,
  data_drift_score FLOAT64,
  prediction_drift_score FLOAT64,
  performance_degradation FLOAT64,
  alert_triggered BOOLEAN DEFAULT FALSE,
  alert_message STRING,
  monitoring_window_start TIMESTAMP,
  monitoring_window_end TIMESTAMP,
  created_timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP()
)
PARTITION BY DATE(metric_timestamp)
CLUSTER BY model_version, metric_name
OPTIONS (
  description = "Model monitoring metrics and drift detection results",
  labels = [("environment", "production"), ("team", "ml_engineering")]
);

-- Create table for feature statistics
CREATE OR REPLACE TABLE `loandefaultprediction-kiran.loan_default_prediction.feature_statistics` (
  feature_name STRING NOT NULL,
  statistic_type STRING NOT NULL, -- 'mean', 'std', 'min', 'max', 'quantile_25', 'quantile_75'
  statistic_value FLOAT64,
  data_window_start TIMESTAMP NOT NULL,
  data_window_end TIMESTAMP NOT NULL,
  model_version STRING,
  created_timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP()
)
PARTITION BY DATE(data_window_start)
CLUSTER BY feature_name, statistic_type
OPTIONS (
  description = "Feature statistics for data drift monitoring",
  labels = [("environment", "production"), ("team", "ml_engineering")]
);

-- Create view for active model information
CREATE OR REPLACE VIEW `loandefaultprediction-kiran.loan_default_prediction.active_model_info` AS
SELECT 
  model_id,
  model_version,
  model_type,
  training_timestamp,
  deployment_timestamp,
  accuracy,
  f1_score,
  precision_score,
  recall,
  auc_score,
  hyperparameters,
  feature_count,
  model_artifact_uri,
  created_by
FROM `loandefaultprediction-kiran.loan_default_prediction.model_registry`
WHERE is_active = TRUE
ORDER BY deployment_timestamp DESC
LIMIT 1;

-- Create view for recent predictions summary
CREATE OR REPLACE VIEW `loandefaultprediction-kiran.loan_default_prediction.recent_predictions_summary` AS
SELECT 
  DATE(prediction_timestamp) as prediction_date,
  model_version,
  COUNT(*) as total_predictions,
  AVG(prediction_probability) as avg_default_probability,
  SUM(CASE WHEN default_prediction = 1 THEN 1 ELSE 0 END) as predicted_defaults,
  ROUND(SUM(CASE WHEN default_prediction = 1 THEN 1 ELSE 0 END) / COUNT(*) * 100, 2) as default_rate_percent
FROM `loandefaultprediction-kiran.loan_default_prediction.loan_predictions`
WHERE prediction_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 30 DAY)
GROUP BY prediction_date, model_version
ORDER BY prediction_date DESC, model_version;

-- Create view for model performance over time
CREATE OR REPLACE VIEW `loandefaultprediction-kiran.loan_default_prediction.model_performance_trends` AS
SELECT 
  DATE(metric_timestamp) as metric_date,
  model_version,
  metric_name,
  AVG(metric_value) as avg_metric_value,
  MIN(metric_value) as min_metric_value,
  MAX(metric_value) as max_metric_value,
  COUNT(CASE WHEN alert_triggered = TRUE THEN 1 END) as alert_count
FROM `loandefaultprediction-kiran.loan_default_prediction.model_monitoring`
WHERE metric_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 90 DAY)
GROUP BY metric_date, model_version, metric_name
ORDER BY metric_date DESC, model_version, metric_name;

-- Insert initial model registry entry (example)
INSERT INTO `loandefaultprediction-kiran.loan_default_prediction.model_registry` 
(
  model_id,
  model_version, 
  model_type,
  training_timestamp,
  accuracy,
  f1_score,
  precision_score,
  recall,
  auc_score,
  hyperparameters,
  feature_count,
  training_data_size,
  validation_data_size,
  is_active,
  model_artifact_uri,
  created_by,
  tags,
  model_description
)
VALUES (
  'gradient_boosting_v1',
  'v1.0.0',
  'gradient_boosting',
  CURRENT_TIMESTAMP(),
  0.85,
  0.82,
  0.80,
  0.84,
  0.88,
  '{"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6, "random_state": 42}',
  15,
  8000,
  2000,
  TRUE,
  'gs://loandefaultprediction-kiran-ml-artifacts/models/gradient_boosting_v1.pkl',
  'ml-pipeline-service@loandefaultprediction-kiran.iam.gserviceaccount.com',
  ['production', 'gradient_boosting', 'undersampling'],
  'Initial gradient boosting model with undersampling for loan default prediction'
);