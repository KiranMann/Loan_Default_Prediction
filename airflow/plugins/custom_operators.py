"""
Custom Airflow operators and hooks for loan default prediction pipeline.

This module provides custom operators specific to ML operations
and integrations with external systems.
"""

from typing import Any, Dict, Optional
from airflow.models import BaseOperator
from airflow.utils.decorators import apply_defaults
from airflow.hooks.base import BaseHook
import logging
import requests
import json


class ModelValidationOperator(BaseOperator):
    """
    Custom operator for model validation.
    
    Validates model performance against predefined thresholds
    before deployment.
    """
    
    template_fields = ('model_path', 'metrics_path')
    
    @apply_defaults
    def __init__(
        self,
        model_path: str,
        metrics_path: str,
        performance_thresholds: Dict[str, float] = None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.performance_thresholds = performance_thresholds or {
            'roc_auc': 0.7,
            'precision': 0.5,
            'recall': 0.6
        }
    
    def execute(self, context: Dict[str, Any]) -> bool:
        """
        Execute model validation.
        
        Args:
            context: Airflow context
            
        Returns:
            True if model passes validation, False otherwise
        """
        import json
        
        logging.info(f"Validating model at {self.model_path}")
        
        # Load metrics
        with open(self.metrics_path, 'r') as f:
            metrics = json.load(f)
        
        # Extract performance metrics
        if 'metrics' in metrics:
            performance_metrics = metrics['metrics']
        else:
            performance_metrics = metrics
        
        # Validate against thresholds
        validation_results = {}
        for metric, threshold in self.performance_thresholds.items():
            if metric in performance_metrics:
                actual_value = performance_metrics[metric]
                passed = actual_value >= threshold
                validation_results[metric] = {
                    'actual': actual_value,
                    'threshold': threshold,
                    'passed': passed
                }
                
                logging.info(f"{metric}: {actual_value:.4f} (threshold: {threshold:.4f}) - {'PASS' if passed else 'FAIL'}")
            else:
                logging.warning(f"Metric {metric} not found in performance metrics")
                validation_results[metric] = {
                    'actual': None,
                    'threshold': threshold,
                    'passed': False
                }
        
        # Overall validation result
        all_passed = all(result['passed'] for result in validation_results.values())
        
        if all_passed:
            logging.info("Model validation PASSED")
        else:
            failed_metrics = [metric for metric, result in validation_results.items() if not result['passed']]
            logging.error(f"Model validation FAILED. Failed metrics: {failed_metrics}")
            raise ValueError(f"Model validation failed for metrics: {failed_metrics}")
        
        return all_passed


class ModelDeploymentOperator(BaseOperator):
    """
    Custom operator for model deployment.
    
    Handles model deployment to production environment.
    """
    
    template_fields = ('model_path', 'deployment_config')
    
    @apply_defaults
    def __init__(
        self,
        model_path: str,
        deployment_config: Dict[str, Any],
        deployment_endpoint: str = None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.model_path = model_path
        self.deployment_config = deployment_config
        self.deployment_endpoint = deployment_endpoint
    
    def execute(self, context: Dict[str, Any]) -> str:
        """
        Execute model deployment.
        
        Args:
            context: Airflow context
            
        Returns:
            Deployment ID or status
        """
        logging.info(f"Deploying model from {self.model_path}")
        
        # In a real implementation, this would:
        # 1. Copy model to production storage
        # 2. Update model serving configuration
        # 3. Perform health checks
        # 4. Update load balancer routing
        
        deployment_info = {
            'model_path': self.model_path,
            'deployment_time': context['execution_date'].isoformat(),
            'config': self.deployment_config,
            'status': 'deployed'
        }
        
        # Simulate deployment API call
        if self.deployment_endpoint:
            try:
                response = requests.post(
                    self.deployment_endpoint,
                    json=deployment_info,
                    timeout=30
                )
                
                if response.status_code == 200:
                    logging.info("Model deployed successfully")
                    return response.json().get('deployment_id', 'unknown')
                else:
                    raise Exception(f"Deployment failed with status {response.status_code}")
                    
            except Exception as e:
                logging.error(f"Deployment failed: {str(e)}")
                raise
        else:
            logging.info("Deployment endpoint not configured. Simulating successful deployment.")
            return "simulated_deployment_id"


class SlackNotificationOperator(BaseOperator):
    """
    Custom operator for Slack notifications.
    
    Sends notifications about pipeline status to Slack.
    """
    
    template_fields = ('message', 'channel')
    
    @apply_defaults
    def __init__(
        self,
        slack_conn_id: str = 'slack_default',
        channel: str = '#ml-alerts',
        message: str = None,
        username: str = 'Airflow-ML',
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.slack_conn_id = slack_conn_id
        self.channel = channel
        self.message = message
        self.username = username
    
    def execute(self, context: Dict[str, Any]) -> None:
        """
        Send Slack notification.
        
        Args:
            context: Airflow context
        """
        # Get Slack webhook URL from connection
        try:
            slack_hook = BaseHook.get_connection(self.slack_conn_id)
            webhook_url = slack_hook.host
        except:
            logging.warning("Slack connection not configured. Skipping notification.")
            return
        
        # Default message if not provided
        if not self.message:
            task_status = context.get('task_instance').current_state()
            dag_id = context.get('dag').dag_id
            task_id = context.get('task').task_id
            execution_date = context.get('execution_date')
            
            self.message = f"Task `{task_id}` in DAG `{dag_id}` {task_status} at {execution_date}"
        
        # Prepare Slack payload
        payload = {
            'channel': self.channel,
            'username': self.username,
            'text': self.message,
            'icon_emoji': ':robot_face:'
        }
        
        try:
            response = requests.post(
                webhook_url,
                data=json.dumps(payload),
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            
            if response.status_code == 200:
                logging.info(f"Slack notification sent to {self.channel}")
            else:
                logging.error(f"Failed to send Slack notification: {response.status_code}")
                
        except Exception as e:
            logging.error(f"Error sending Slack notification: {str(e)}")


class DataQualityCheckOperator(BaseOperator):
    """
    Custom operator for data quality checks.
    
    Performs comprehensive data quality validation.
    """
    
    template_fields = ('data_path',)
    
    @apply_defaults
    def __init__(
        self,
        data_path: str,
        quality_checks: Dict[str, Any] = None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.data_path = data_path
        self.quality_checks = quality_checks or {
            'min_rows': 1000,
            'max_missing_rate': 0.1,
            'required_columns': ['Default'],
            'numeric_columns_range': {}
        }
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute data quality checks.
        
        Args:
            context: Airflow context
            
        Returns:
            Data quality report
        """
        import pandas as pd
        
        logging.info(f"Performing data quality checks on {self.data_path}")
        
        # Load data
        df = pd.read_csv(self.data_path)
        
        quality_report = {
            'data_path': self.data_path,
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'checks': {},
            'passed': True
        }
        
        # Check minimum rows
        min_rows = self.quality_checks.get('min_rows', 0)
        rows_check = len(df) >= min_rows
        quality_report['checks']['min_rows'] = {
            'expected': min_rows,
            'actual': len(df),
            'passed': rows_check
        }
        
        if not rows_check:
            quality_report['passed'] = False
            logging.error(f"Data has {len(df)} rows, minimum required: {min_rows}")
        
        # Check missing value rate
        max_missing_rate = self.quality_checks.get('max_missing_rate', 1.0)
        missing_rate = df.isnull().sum().sum() / (len(df) * len(df.columns))
        missing_check = missing_rate <= max_missing_rate
        quality_report['checks']['missing_rate'] = {
            'expected_max': max_missing_rate,
            'actual': missing_rate,
            'passed': missing_check
        }
        
        if not missing_check:
            quality_report['passed'] = False
            logging.error(f"Missing value rate {missing_rate:.4f} exceeds threshold {max_missing_rate}")
        
        # Check required columns
        required_columns = self.quality_checks.get('required_columns', [])
        missing_columns = set(required_columns) - set(df.columns)
        columns_check = len(missing_columns) == 0
        quality_report['checks']['required_columns'] = {
            'expected': required_columns,
            'missing': list(missing_columns),
            'passed': columns_check
        }
        
        if not columns_check:
            quality_report['passed'] = False
            logging.error(f"Missing required columns: {missing_columns}")
        
        if quality_report['passed']:
            logging.info("All data quality checks passed")
        else:
            failed_checks = [check for check, result in quality_report['checks'].items() if not result['passed']]
            raise ValueError(f"Data quality checks failed: {failed_checks}")
        
        return quality_report


class MLFlowTrackingHook(BaseHook):
    """
    Custom hook for MLFlow integration.
    
    Provides methods to log experiments and models to MLFlow.
    """
    
    def __init__(self, mlflow_conn_id: str = 'mlflow_default'):
        self.mlflow_conn_id = mlflow_conn_id
        self._client = None
    
    def get_client(self):
        """Get MLFlow client."""
        if self._client is None:
            try:
                import mlflow
                connection = self.get_connection(self.mlflow_conn_id)
                mlflow.set_tracking_uri(connection.host)
                self._client = mlflow.tracking.MlflowClient()
            except ImportError:
                raise ImportError("MLFlow not installed. Install with: pip install mlflow")
            except:
                logging.warning("MLFlow connection not configured. Using local tracking.")
                import mlflow
                self._client = mlflow.tracking.MlflowClient()
        
        return self._client
    
    def log_metrics(self, run_id: str, metrics: Dict[str, float]) -> None:
        """Log metrics to MLFlow."""
        client = self.get_client()
        
        for metric_name, value in metrics.items():
            client.log_metric(run_id, metric_name, value)
    
    def log_model(self, run_id: str, model_path: str, model_name: str) -> None:
        """Log model to MLFlow."""
        import mlflow
        
        with mlflow.start_run(run_id=run_id):
            mlflow.sklearn.log_model(
                sk_model=model_path,
                artifact_path=model_name
            )
    
    def create_experiment(self, experiment_name: str) -> str:
        """Create MLFlow experiment."""
        client = self.get_client()
        
        try:
            experiment_id = client.create_experiment(experiment_name)
        except:
            experiment = client.get_experiment_by_name(experiment_name)
            experiment_id = experiment.experiment_id
        
        return experiment_id