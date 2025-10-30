"""
Default Airflow DAG for loan default prediction training pipeline.

This DAG orchestrates the complete ML workflow including data processing,
feature engineering, model training, evaluation, and monitoring.
"""

from datetime import datetime, timedelta
import sys
import os

# Add the project root to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.filesystem import FileSensor

# Import our pipeline module
from modules.pipeline_airflow import (
    load_and_validate_data,
    feature_engineering,
    train_model,
    evaluate_model,
    monitor_model,
    notify_completion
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

# Define the DAG
dag = DAG(
    'loan_default_prediction_training',
    default_args=default_args,
    description='Complete ML pipeline for loan default prediction',
    schedule_interval=None,  # Manual trigger
    catchup=False,
    tags=['ml', 'loan-default', 'training'],
    max_active_runs=1
)

# Define tasks
load_data_task = PythonOperator(
    task_id='load_and_validate_data',
    python_callable=load_and_validate_data,
    dag=dag,
    pool='ml_pool',
    pool_slots=1
)

feature_engineering_task = PythonOperator(
    task_id='feature_engineering',
    python_callable=feature_engineering,
    dag=dag,
    pool='ml_pool',
    pool_slots=1
)

train_model_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag,
    pool='ml_pool',
    pool_slots=2  # More resources for training
)

evaluate_model_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag,
    pool='ml_pool',
    pool_slots=1
)

monitor_model_task = PythonOperator(
    task_id='monitor_model',
    python_callable=monitor_model,
    dag=dag,
    pool='ml_pool',
    pool_slots=1
)

notify_task = PythonOperator(
    task_id='notify_completion',
    python_callable=notify_completion,
    dag=dag
)

# Set task dependencies
load_data_task >> feature_engineering_task >> train_model_task
train_model_task >> [evaluate_model_task, monitor_model_task] >> notify_task