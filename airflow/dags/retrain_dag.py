"""
Retraining DAG for loan default prediction.

This DAG handles scheduled retraining based on data drift detection
and performance monitoring.
"""

from datetime import datetime, timedelta
import sys
import os

# Add the project root to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.filesystem import FileSensor
from airflow.operators.python import BranchPythonOperator

# Import our pipeline module
from modules.pipeline_airflow import (
    load_and_validate_data,
    feature_engineering,
    train_model,
    evaluate_model,
    monitor_model,
    notify_completion,
    check_retraining_criteria
)

# Default arguments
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

# Define the retraining DAG
dag = DAG(
    'loan_default_prediction_retraining',
    default_args=default_args,
    description='Scheduled retraining pipeline for loan default prediction',
    schedule_interval=timedelta(days=30),  # Monthly retraining check
    catchup=False,
    tags=['ml', 'loan-default', 'retraining'],
    max_active_runs=1
)


def branch_on_retraining_decision(**context):
    """Branch based on retraining criteria."""
    should_retrain = context['task_instance'].xcom_pull(task_ids='check_retraining_criteria')
    
    if should_retrain:
        return 'retrain_load_and_validate_data'
    else:
        return 'skip_retraining'


def skip_retraining(**context):
    """Skip retraining notification."""
    import logging
    logging.info("Retraining not needed. Skipping retraining pipeline.")
    return "Retraining skipped"


# Define tasks
check_criteria_task = PythonOperator(
    task_id='check_retraining_criteria',
    python_callable=check_retraining_criteria,
    dag=dag
)

branch_task = BranchPythonOperator(
    task_id='branch_on_criteria',
    python_callable=branch_on_retraining_decision,
    dag=dag
)

skip_task = PythonOperator(
    task_id='skip_retraining',
    python_callable=skip_retraining,
    dag=dag
)

# Retraining pipeline tasks
retrain_load_data = PythonOperator(
    task_id='retrain_load_and_validate_data',
    python_callable=load_and_validate_data,
    dag=dag,
    pool='ml_pool',
    pool_slots=1
)

retrain_feature_engineering = PythonOperator(
    task_id='retrain_feature_engineering',
    python_callable=feature_engineering,
    dag=dag,
    pool='ml_pool',
    pool_slots=1
)

retrain_model_task = PythonOperator(
    task_id='retrain_model',
    python_callable=train_model,
    dag=dag,
    pool='ml_pool',
    pool_slots=2
)

retrain_evaluate = PythonOperator(
    task_id='retrain_evaluate_model',
    python_callable=evaluate_model,
    dag=dag,
    pool='ml_pool',
    pool_slots=1
)

retrain_monitor = PythonOperator(
    task_id='retrain_monitor_model',
    python_callable=monitor_model,
    dag=dag,
    pool='ml_pool',
    pool_slots=1
)

retrain_notify = PythonOperator(
    task_id='retrain_notify_completion',
    python_callable=notify_completion,
    dag=dag
)

# Set task dependencies
check_criteria_task >> branch_task
branch_task >> skip_task
branch_task >> retrain_load_data >> retrain_feature_engineering >> retrain_model_task
retrain_model_task >> [retrain_evaluate, retrain_monitor] >> retrain_notify