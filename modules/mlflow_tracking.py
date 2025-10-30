"""
MLflow Configuration and Tracking Module
Provides centralized MLflow setup and experiment tracking for the loan default prediction pipeline
"""

import os
import mlflow
import mlflow.sklearn
import mlflow.artifacts
from mlflow.tracking import MlflowClient
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np
from datetime import datetime
import json
import warnings
from google.cloud import secretmanager
from google.cloud import storage
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLflowConfig:
    """MLflow configuration manager for GCP integration"""
    
    def __init__(self, project_id: str = None, experiment_name: str = "loan_default_prediction"):
        self.project_id = project_id or os.getenv('GOOGLE_CLOUD_PROJECT', 'loandefaultprediction-kiran')
        self.experiment_name = experiment_name
        self.client = None
        self.experiment_id = None
        
        # GCP-specific configurations
        self.mlflow_artifacts_bucket = f"{self.project_id}-mlflow-artifacts"
        self.secret_manager_client = secretmanager.SecretManagerServiceClient()
        
        # Initialize MLflow
        self._setup_mlflow()
    
    def _get_secret(self, secret_id: str) -> str:
        """Retrieve secret from Google Secret Manager"""
        try:
            name = f"projects/{self.project_id}/secrets/{secret_id}/versions/latest"
            response = self.secret_manager_client.access_secret_version(request={"name": name})
            return response.payload.data.decode("UTF-8")
        except Exception as e:
            logger.warning(f"Could not retrieve secret {secret_id}: {e}")
            return None
    
    def _setup_mlflow(self):
        """Setup MLflow tracking URI and backend store"""
        try:
            # Try to get database connection from Secret Manager
            db_connection = self._get_secret("mlflow-db-connection")
            
            if db_connection:
                # Production setup with Cloud SQL backend
                mlflow.set_tracking_uri(f"postgresql://{db_connection}")
                logger.info("MLflow configured with Cloud SQL backend")
            else:
                # Fallback to local SQLite for development
                mlflow_dir = "/tmp/mlflow"
                os.makedirs(mlflow_dir, exist_ok=True)
                mlflow.set_tracking_uri(f"file://{mlflow_dir}")
                logger.info("MLflow configured with local SQLite backend")
            
            # Set artifact store to GCS
            artifact_uri = f"gs://{self.mlflow_artifacts_bucket}"
            os.environ['MLFLOW_DEFAULT_ARTIFACT_ROOT'] = artifact_uri
            
            # Initialize client and experiment
            self.client = MlflowClient()
            self._create_or_get_experiment()
            
        except Exception as e:
            logger.error(f"Failed to setup MLflow: {e}")
            # Fallback to local setup
            mlflow.set_tracking_uri("file:///tmp/mlflow")
            self.client = MlflowClient()
            self._create_or_get_experiment()
    
    def _create_or_get_experiment(self):
        """Create or get existing experiment"""
        try:
            experiment = self.client.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                self.experiment_id = self.client.create_experiment(
                    name=self.experiment_name,
                    artifact_location=f"gs://{self.mlflow_artifacts_bucket}/{self.experiment_name}",
                    tags={
                        "project": "loan_default_prediction",
                        "team": "ml_engineering",
                        "environment": "production",
                        "gcp_project": self.project_id
                    }
                )
                logger.info(f"Created new experiment: {self.experiment_name}")
            else:
                self.experiment_id = experiment.experiment_id
                logger.info(f"Using existing experiment: {self.experiment_name}")
                
            mlflow.set_experiment(self.experiment_name)
            
        except Exception as e:
            logger.error(f"Failed to create/get experiment: {e}")
            self.experiment_id = "0"  # Default experiment

class MLflowTracker:
    """MLflow experiment tracker for ML pipeline components"""
    
    def __init__(self, config: MLflowConfig = None):
        self.config = config or MLflowConfig()
        self.run_id = None
        self.run_name = None
    
    def start_run(self, run_name: str = None, tags: Dict[str, str] = None) -> str:
        """Start a new MLflow run"""
        self.run_name = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        default_tags = {
            "mlflow.runName": self.run_name,
            "pipeline_stage": "unknown",
            "model_type": "gradient_boosting",
            "project": "loan_default_prediction",
            "environment": os.getenv('ENVIRONMENT', 'development')
        }
        
        if tags:
            default_tags.update(tags)
        
        mlflow.start_run(run_name=self.run_name, tags=default_tags)
        self.run_id = mlflow.active_run().info.run_id
        
        logger.info(f"Started MLflow run: {self.run_name} ({self.run_id})")
        return self.run_id
    
    def log_data_processing_metrics(self, 
                                  original_shape: tuple, 
                                  processed_shape: tuple,
                                  processing_time: float,
                                  missing_values_handled: int = 0,
                                  outliers_removed: int = 0):
        """Log data processing metrics"""
        mlflow.log_metrics({
            "original_rows": original_shape[0],
            "original_columns": original_shape[1],
            "processed_rows": processed_shape[0],
            "processed_columns": processed_shape[1],
            "data_processing_time": processing_time,
            "missing_values_handled": missing_values_handled,
            "outliers_removed": outliers_removed,
            "data_retention_rate": processed_shape[0] / original_shape[0] if original_shape[0] > 0 else 0
        })
        
        mlflow.log_params({
            "original_shape": f"{original_shape[0]}x{original_shape[1]}",
            "processed_shape": f"{processed_shape[0]}x{processed_shape[1]}"
        })
    
    def log_feature_engineering_metrics(self, 
                                      original_features: List[str],
                                      selected_features: List[str],
                                      feature_importance_scores: Optional[np.ndarray] = None,
                                      selection_method: str = "SelectKBest"):
        """Log feature engineering metrics"""
        mlflow.log_metrics({
            "original_feature_count": len(original_features),
            "selected_feature_count": len(selected_features),
            "feature_reduction_ratio": len(selected_features) / len(original_features) if len(original_features) > 0 else 0
        })
        
        mlflow.log_params({
            "feature_selection_method": selection_method,
            "original_features": original_features[:10],  # Log first 10 to avoid overflow
            "selected_features": selected_features[:10]
        })
        
        # Log feature importance as artifact
        if feature_importance_scores is not None:
            feature_importance_df = pd.DataFrame({
                'feature': selected_features,
                'importance': feature_importance_scores
            }).sort_values('importance', ascending=False)
            
            feature_importance_df.to_csv("/tmp/feature_importance.csv", index=False)
            mlflow.log_artifact("/tmp/feature_importance.csv", "feature_analysis")
    
    def log_model_training_metrics(self, 
                                 model, 
                                 train_metrics: Dict[str, float],
                                 validation_metrics: Dict[str, float],
                                 hyperparameters: Dict[str, Any],
                                 training_time: float,
                                 cv_scores: Optional[np.ndarray] = None):
        """Log model training metrics and artifacts"""
        
        # Log training metrics
        for metric_name, value in train_metrics.items():
            mlflow.log_metric(f"train_{metric_name}", value)
        
        # Log validation metrics
        for metric_name, value in validation_metrics.items():
            mlflow.log_metric(f"val_{metric_name}", value)
        
        # Log hyperparameters
        mlflow.log_params(hyperparameters)
        
        # Log training time
        mlflow.log_metric("training_time_seconds", training_time)
        
        # Log cross-validation scores if available
        if cv_scores is not None:
            mlflow.log_metrics({
                "cv_mean": np.mean(cv_scores),
                "cv_std": np.std(cv_scores),
                "cv_min": np.min(cv_scores),
                "cv_max": np.max(cv_scores)
            })
        
        # Log model
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name="loan_default_gradient_boosting",
            signature=mlflow.models.infer_signature(
                model_input=None,  # Will be updated when we have training data
                model_output=None   # Will be updated when we have predictions
            )
        )
        
        logger.info("Logged model training metrics and artifacts")
    
    def log_model_evaluation_metrics(self, 
                                   evaluation_metrics: Dict[str, float],
                                   confusion_matrix: np.ndarray,
                                   classification_report: Dict,
                                   roc_auc_score: float,
                                   feature_importance: Optional[np.ndarray] = None):
        """Log model evaluation metrics and artifacts"""
        
        # Log evaluation metrics
        mlflow.log_metrics(evaluation_metrics)
        mlflow.log_metric("roc_auc_score", roc_auc_score)
        
        # Log confusion matrix as artifact
        cm_df = pd.DataFrame(confusion_matrix, 
                           index=['Actual_0', 'Actual_1'], 
                           columns=['Predicted_0', 'Predicted_1'])
        cm_df.to_csv("/tmp/confusion_matrix.csv")
        mlflow.log_artifact("/tmp/confusion_matrix.csv", "evaluation")
        
        # Log classification report
        with open("/tmp/classification_report.json", 'w') as f:
            json.dump(classification_report, f, indent=2)
        mlflow.log_artifact("/tmp/classification_report.json", "evaluation")
        
        logger.info("Logged model evaluation metrics and artifacts")
    
    def log_monitoring_metrics(self, 
                             drift_scores: Dict[str, float],
                             performance_metrics: Dict[str, float],
                             alert_status: str = "normal"):
        """Log model monitoring metrics"""
        
        # Log drift scores
        for feature, score in drift_scores.items():
            mlflow.log_metric(f"drift_score_{feature}", score)
        
        # Log performance metrics
        for metric, value in performance_metrics.items():
            mlflow.log_metric(f"monitoring_{metric}", value)
        
        # Log overall drift score
        max_drift = max(drift_scores.values()) if drift_scores else 0
        mlflow.log_metric("max_drift_score", max_drift)
        
        # Log alert status
        mlflow.log_param("alert_status", alert_status)
        
        logger.info("Logged monitoring metrics")
    
    def log_artifact_from_gcs(self, gcs_uri: str, artifact_path: str = None):
        """Log artifact from Google Cloud Storage"""
        try:
            # Download from GCS and log to MLflow
            client = storage.Client()
            bucket_name = gcs_uri.replace("gs://", "").split("/")[0]
            blob_path = "/".join(gcs_uri.replace("gs://", "").split("/")[1:])
            
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_path)
            
            local_path = f"/tmp/{os.path.basename(blob_path)}"
            blob.download_to_filename(local_path)
            
            mlflow.log_artifact(local_path, artifact_path)
            logger.info(f"Logged artifact from GCS: {gcs_uri}")
            
        except Exception as e:
            logger.error(f"Failed to log artifact from GCS: {e}")
    
    def register_model(self, 
                      model_name: str,
                      model_version: str = None,
                      stage: str = "Staging",
                      description: str = None) -> str:
        """Register model in MLflow model registry"""
        try:
            if not model_version:
                model_version = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            model_uri = f"runs:/{self.run_id}/model"
            
            # Register the model
            model_version_obj = mlflow.register_model(
                model_uri=model_uri,
                name=model_name,
                tags={
                    "project": "loan_default_prediction",
                    "environment": "production",
                    "model_type": "gradient_boosting"
                }
            )
            
            # Transition to specified stage
            self.config.client.transition_model_version_stage(
                name=model_name,
                version=model_version_obj.version,
                stage=stage
            )
            
            if description:
                self.config.client.update_model_version(
                    name=model_name,
                    version=model_version_obj.version,
                    description=description
                )
            
            logger.info(f"Registered model {model_name} version {model_version_obj.version} in stage {stage}")
            return model_version_obj.version
            
        except Exception as e:
            logger.error(f"Failed to register model: {e}")
            return None
    
    def end_run(self, status: str = "FINISHED"):
        """End the current MLflow run"""
        if mlflow.active_run():
            mlflow.end_run(status=status)
            logger.info(f"Ended MLflow run: {self.run_name}")
        self.run_id = None
        self.run_name = None

# Utility functions for easy integration
def get_mlflow_tracker(experiment_name: str = "loan_default_prediction") -> MLflowTracker:
    """Get MLflow tracker instance"""
    config = MLflowConfig(experiment_name=experiment_name)
    return MLflowTracker(config)

def log_experiment_info(run_name: str, tags: Dict[str, str] = None):
    """Decorator to automatically start and end MLflow runs"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            tracker = get_mlflow_tracker()
            tracker.start_run(run_name=run_name, tags=tags)
            try:
                result = func(*args, **kwargs)
                tracker.end_run(status="FINISHED")
                return result
            except Exception as e:
                tracker.end_run(status="FAILED")
                raise e
        return wrapper
    return decorator

# Initialize global tracker instance
_global_tracker = None

def get_global_tracker() -> MLflowTracker:
    """Get global MLflow tracker instance"""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = get_mlflow_tracker()
    return _global_tracker