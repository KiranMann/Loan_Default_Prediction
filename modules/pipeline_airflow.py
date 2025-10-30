"""
Airflow DAG for loan default prediction ML pipeline orchestration.

This module defines Airflow DAGs for training workflow and retraining schedules
for the loan default prediction ML pipeline.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.sensors.filesystem import FileSensor
import pandas as pd
import os
import logging

# Default arguments for DAG
default_args = {
    'owner': 'ml-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'email': ['ml-team@company.com']
}

# Configuration
CONFIG = {
    'data_path': '/opt/airflow/data',
    'models_path': '/opt/airflow/artifacts/models',
    'metrics_path': '/opt/airflow/artifacts/metrics',
    'reports_path': '/opt/airflow/artifacts/reports'
}


def load_and_validate_data(**context):
    """Load and validate input data."""
    from modules.schema_validation import validate_dataframe
    from modules.data_processing import DataProcessor
    
    logging.info("Starting data loading and validation...")
    
    # Load data
    data_file = os.path.join(CONFIG['data_path'], 'processed_data.csv')
    df = pd.read_csv(data_file)
    
    # Validate data schema
    validation_results = validate_dataframe(df)
    
    if not validation_results['is_valid']:
        raise ValueError(f"Data validation failed: {validation_results['errors']}")
    
    # Initialize data processor and clean data
    processor = DataProcessor()
    df_clean = processor.clean_data(df)
    
    # Save cleaned data
    output_path = os.path.join(CONFIG['data_path'], 'cleaned_data.csv')
    df_clean.to_csv(output_path, index=False)
    
    logging.info(f"Data validation completed. Processed {len(df_clean)} records.")
    return output_path


def feature_engineering(**context):
    """Perform feature engineering."""
    from modules.feature_engineering import FeatureEngineer
    import joblib
    
    logging.info("Starting feature engineering...")
    
    # Load cleaned data
    data_path = context['task_instance'].xcom_pull(task_ids='load_and_validate_data')
    df = pd.read_csv(data_path)
    
    # Separate features and target
    X = df.drop('Default', axis=1)
    y = df['Default']
    
    # Initialize feature engineer
    feature_engineer = FeatureEngineer()
    
    # Apply feature engineering
    X_engineered = feature_engineer.fit_transform(X, y)
    
    # Combine with target
    df_engineered = X_engineered.copy()
    df_engineered['Default'] = y
    
    # Save engineered features
    output_path = os.path.join(CONFIG['data_path'], 'engineered_features.csv')
    df_engineered.to_csv(output_path, index=False)
    
    # Save feature engineer
    fe_path = os.path.join(CONFIG['models_path'], 'feature_engineer.pkl')
    os.makedirs(os.path.dirname(fe_path), exist_ok=True)
    feature_engineer.save_feature_engineer(os.path.dirname(fe_path))
    
    logging.info(f"Feature engineering completed. Shape: {df_engineered.shape}")
    return output_path


def train_model(**context):
    """Train the loan default prediction model."""
    from modules.model_training import ModelTrainer
    from sklearn.model_selection import train_test_split
    import json
    
    logging.info("Starting model training...")
    
    # Load engineered features
    data_path = context['task_instance'].xcom_pull(task_ids='feature_engineering')
    df = pd.read_csv(data_path)
    
    X = df.drop('Default', axis=1)
    y = df['Default']
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Train models with different sampling strategies
    sampling_results = trainer.train_with_sampling(X_train, y_train, X_val, y_val)
    
    # Tune best model (Gradient Boosting with undersampling)
    tuning_results = trainer.tune_best_model(X_train, y_train)
    
    # Train final model
    final_model = trainer.train_final_model(X_train, y_train)
    
    # Save model
    model_path = trainer.save_model(CONFIG['models_path'])
    
    # Save training metrics
    metrics = {
        'sampling_results': {k: v for k, v in sampling_results.items() if 'pipeline' not in k and 'model' not in k},
        'tuning_results': {
            'best_params': tuning_results['best_params'],
            'best_score': tuning_results['best_score']
        },
        'model_info': trainer.get_model_info()
    }
    
    metrics_path = os.path.join(CONFIG['metrics_path'], 'training_metrics.json')
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logging.info(f"Model training completed. Model saved to {model_path}")
    return model_path


def evaluate_model(**context):
    """Evaluate the trained model."""
    from modules.evaluation import ModelEvaluator
    import joblib
    import json
    
    logging.info("Starting model evaluation...")
    
    # Load model and data
    model_path = context['task_instance'].xcom_pull(task_ids='train_model')
    data_path = context['task_instance'].xcom_pull(task_ids='feature_engineering')
    
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    
    X = df.drop('Default', axis=1)
    y = df['Default']
    
    # Make predictions
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1]
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate model
    metrics = evaluator.evaluate_model(y, y_pred, y_pred_proba, "gradient_boosting_model")
    
    # Generate evaluation report
    reports_dir = os.path.join(CONFIG['reports_path'], 'evaluation')
    os.makedirs(reports_dir, exist_ok=True)
    
    report = evaluator.generate_evaluation_report("gradient_boosting_model", reports_dir)
    
    # Save evaluation metrics
    eval_metrics_path = os.path.join(CONFIG['metrics_path'], 'evaluation_metrics.json')
    with open(eval_metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logging.info("Model evaluation completed.")
    return eval_metrics_path


def monitor_model(**context):
    """Monitor model for drift and performance."""
    from modules.monitoring import ModelMonitor
    import joblib
    import json
    
    logging.info("Starting model monitoring...")
    
    # Load model and data
    model_path = context['task_instance'].xcom_pull(task_ids='train_model')
    data_path = context['task_instance'].xcom_pull(task_ids='feature_engineering')
    
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    
    # Initialize monitor
    monitor = ModelMonitor()
    
    # Set reference data (using current data as baseline for demo)
    X = df.drop('Default', axis=1)
    y = df['Default']
    monitor.set_reference_data(X, y)
    
    # Simulate monitoring with same data (in production, use new data)
    drift_results = monitor.detect_data_drift(X)
    
    # Monitor performance
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1]
    performance_results = monitor.monitor_model_performance(y, y_pred, y_pred_proba)
    
    # Generate monitoring report
    monitoring_report = monitor.generate_monitoring_report()
    
    # Save monitoring results
    monitoring_path = os.path.join(CONFIG['reports_path'], 'monitoring')
    os.makedirs(monitoring_path, exist_ok=True)
    
    full_report = {
        'drift_results': drift_results,
        'performance_results': performance_results,
        'monitoring_report': monitoring_report
    }
    
    report_path = os.path.join(monitoring_path, f'monitoring_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
    with open(report_path, 'w') as f:
        json.dump(full_report, f, indent=2)
    
    logging.info("Model monitoring completed.")
    return report_path


def notify_completion(**context):
    """Send notification about pipeline completion."""
    import json
    
    logging.info("Pipeline completed successfully!")
    
    # Collect results from all tasks
    results = {
        'data_path': context['task_instance'].xcom_pull(task_ids='load_and_validate_data'),
        'features_path': context['task_instance'].xcom_pull(task_ids='feature_engineering'),
        'model_path': context['task_instance'].xcom_pull(task_ids='train_model'),
        'evaluation_path': context['task_instance'].xcom_pull(task_ids='evaluate_model'),
        'monitoring_path': context['task_instance'].xcom_pull(task_ids='monitor_model'),
        'completion_time': datetime.now().isoformat()
    }
    
    # Save pipeline summary
    summary_path = os.path.join(CONFIG['reports_path'], 'pipeline_summary.json')
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logging.info(f"Pipeline summary saved to {summary_path}")
    
    # In production, you would send email/Slack notifications here
    return summary_path


# Define the main training DAG
training_dag = DAG(
    'loan_default_prediction_training',
    default_args=default_args,
    description='Complete ML pipeline for loan default prediction training',
    schedule_interval=None,  # Manual trigger
    catchup=False,
    tags=['ml', 'loan-default', 'training']
)

# Define tasks
load_data_task = PythonOperator(
    task_id='load_and_validate_data',
    python_callable=load_and_validate_data,
    dag=training_dag
)

feature_engineering_task = PythonOperator(
    task_id='feature_engineering',
    python_callable=feature_engineering,
    dag=training_dag
)

train_model_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=training_dag
)

evaluate_model_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=training_dag
)

monitor_model_task = PythonOperator(
    task_id='monitor_model',
    python_callable=monitor_model,
    dag=training_dag
)

notify_task = PythonOperator(
    task_id='notify_completion',
    python_callable=notify_completion,
    dag=training_dag
)

# Set task dependencies
load_data_task >> feature_engineering_task >> train_model_task
train_model_task >> [evaluate_model_task, monitor_model_task] >> notify_task


# Define the retraining DAG (scheduled)
retraining_dag = DAG(
    'loan_default_prediction_retraining',
    default_args=default_args,
    description='Scheduled retraining pipeline for loan default prediction',
    schedule_interval=timedelta(days=30),  # Monthly retraining
    catchup=False,
    tags=['ml', 'loan-default', 'retraining']
)


def check_retraining_criteria(**context):
    """Check if model retraining is needed."""
    from modules.monitoring import ModelMonitor
    import json
    
    logging.info("Checking retraining criteria...")
    
    # Load latest monitoring report
    monitoring_dir = os.path.join(CONFIG['reports_path'], 'monitoring')
    
    if not os.path.exists(monitoring_dir):
        logging.info("No monitoring reports found. Triggering retraining.")
        return True
    
    # Get latest monitoring report
    reports = [f for f in os.listdir(monitoring_dir) if f.endswith('.json')]
    if not reports:
        logging.info("No monitoring reports found. Triggering retraining.")
        return True
    
    latest_report_path = os.path.join(monitoring_dir, max(reports))
    
    with open(latest_report_path, 'r') as f:
        report = json.load(f)
    
    # Check drift and performance criteria
    drift_detected = report.get('drift_results', {}).get('overall_drift_detected', False)
    performance_degradation = False
    
    if 'performance_results' in report and 'comparison' in report['performance_results']:
        degraded_metrics = [
            metric for metric, comp in report['performance_results']['comparison'].items()
            if comp['degradation_detected']
        ]
        performance_degradation = len(degraded_metrics) > 0
    
    should_retrain = drift_detected or performance_degradation
    
    logging.info(f"Retraining needed: {should_retrain} (drift: {drift_detected}, performance: {performance_degradation})")
    
    return should_retrain


check_criteria_task = PythonOperator(
    task_id='check_retraining_criteria',
    python_callable=check_retraining_criteria,
    dag=retraining_dag
)

# File sensor to check for new data
new_data_sensor = FileSensor(
    task_id='wait_for_new_data',
    filepath=os.path.join(CONFIG['data_path'], 'processed_data.csv'),
    fs_conn_id='fs_default',
    dag=retraining_dag,
    timeout=60*60*24,  # 24 hours timeout
    poke_interval=60*60  # Check every hour
)

# Conditional retraining tasks (reuse the same functions from training DAG)
retrain_load_data = PythonOperator(
    task_id='retrain_load_and_validate_data',
    python_callable=load_and_validate_data,
    dag=retraining_dag
)

retrain_feature_engineering = PythonOperator(
    task_id='retrain_feature_engineering',
    python_callable=feature_engineering,
    dag=retraining_dag
)

retrain_model = PythonOperator(
    task_id='retrain_model',
    python_callable=train_model,
    dag=retraining_dag
)

retrain_evaluate = PythonOperator(
    task_id='retrain_evaluate_model',
    python_callable=evaluate_model,
    dag=retraining_dag
)

retrain_monitor = PythonOperator(
    task_id='retrain_monitor_model',
    python_callable=monitor_model,
    dag=retraining_dag
)

retrain_notify = PythonOperator(
    task_id='retrain_notify_completion',
    python_callable=notify_completion,
    dag=retraining_dag
)

# Set retraining task dependencies
new_data_sensor >> check_criteria_task
check_criteria_task >> retrain_load_data >> retrain_feature_engineering >> retrain_model
retrain_model >> [retrain_evaluate, retrain_monitor] >> retrain_notify