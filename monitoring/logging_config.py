import logging
import json
import os
from datetime import datetime
from google.cloud import logging as cloud_logging
from google.cloud import monitoring_v3
import structlog

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

class GCPLogger:
    """Centralized logging for ML pipeline with Google Cloud Logging integration"""
    
    def __init__(self, project_id: str = None, service_name: str = "loan-default-prediction"):
        self.project_id = project_id or os.getenv('GOOGLE_CLOUD_PROJECT', 'loandefaultprediction-kiran')
        self.service_name = service_name
        
        # Initialize Google Cloud Logging client
        try:
            self.cloud_logging_client = cloud_logging.Client(project=self.project_id)
            self.cloud_logging_client.setup_logging()
        except Exception as e:
            print(f"Warning: Could not initialize Cloud Logging: {e}")
            self.cloud_logging_client = None
        
        # Initialize Cloud Monitoring client for custom metrics
        try:
            self.monitoring_client = monitoring_v3.MetricServiceClient()
            self.project_path = f"projects/{self.project_id}"
        except Exception as e:
            print(f"Warning: Could not initialize Cloud Monitoring: {e}")
            self.monitoring_client = None
        
        # Configure structured logger
        self.logger = structlog.get_logger(service=service_name, project=self.project_id)
    
    def log_prediction(self, loan_id: str, features: dict, prediction: dict, model_version: str):
        """Log prediction details"""
        self.logger.info(
            "prediction_made",
            loan_id=loan_id,
            model_version=model_version,
            prediction_probability=prediction.get('probability'),
            prediction_result=prediction.get('result'),
            feature_count=len(features),
            timestamp=datetime.utcnow().isoformat()
        )
    
    def log_model_training(self, model_version: str, metrics: dict, training_config: dict):
        """Log model training details"""
        self.logger.info(
            "model_trained",
            model_version=model_version,
            accuracy=metrics.get('accuracy'),
            f1_score=metrics.get('f1_score'),
            precision=metrics.get('precision'),
            recall=metrics.get('recall'),
            auc_score=metrics.get('auc_score'),
            training_samples=training_config.get('training_samples'),
            validation_samples=training_config.get('validation_samples'),
            hyperparameters=training_config.get('hyperparameters'),
            timestamp=datetime.utcnow().isoformat()
        )
    
    def log_data_drift(self, drift_scores: dict, threshold: float, alert_triggered: bool):
        """Log data drift detection results"""
        self.logger.warning(
            "data_drift_detected" if alert_triggered else "data_drift_check",
            drift_scores=drift_scores,
            threshold=threshold,
            alert_triggered=alert_triggered,
            max_drift_score=max(drift_scores.values()) if drift_scores else 0,
            timestamp=datetime.utcnow().isoformat()
        )
    
    def log_performance_degradation(self, current_metrics: dict, baseline_metrics: dict, degradation_pct: float):
        """Log model performance degradation"""
        self.logger.warning(
            "performance_degradation",
            current_accuracy=current_metrics.get('accuracy'),
            baseline_accuracy=baseline_metrics.get('accuracy'),
            degradation_percentage=degradation_pct,
            current_f1=current_metrics.get('f1_score'),
            baseline_f1=baseline_metrics.get('f1_score'),
            timestamp=datetime.utcnow().isoformat()
        )
    
    def log_error(self, error_type: str, error_message: str, context: dict = None):
        """Log errors with context"""
        self.logger.error(
            "error_occurred",
            error_type=error_type,
            error_message=error_message,
            context=context or {},
            timestamp=datetime.utcnow().isoformat()
        )
    
    def log_pipeline_event(self, event_type: str, stage: str, status: str, duration: float = None, metadata: dict = None):
        """Log ML pipeline events"""
        self.logger.info(
            "pipeline_event",
            event_type=event_type,
            stage=stage,
            status=status,
            duration_seconds=duration,
            metadata=metadata or {},
            timestamp=datetime.utcnow().isoformat()
        )
    
    def write_custom_metric(self, metric_name: str, value: float, labels: dict = None):
        """Write custom metrics to Cloud Monitoring"""
        if not self.monitoring_client:
            return
        
        try:
            series = monitoring_v3.TimeSeries()
            series.metric.type = f"custom.googleapis.com/ml/{metric_name}"
            
            # Add labels
            if labels:
                for key, label_value in labels.items():
                    series.metric.labels[key] = str(label_value)
            
            series.resource.type = "global"
            series.resource.labels["project_id"] = self.project_id
            
            # Create a data point
            now = datetime.utcnow()
            seconds = int(now.timestamp())
            nanos = int((now.timestamp() - seconds) * 10**9)
            
            interval = monitoring_v3.TimeInterval(
                {"end_time": {"seconds": seconds, "nanos": nanos}}
            )
            point = monitoring_v3.Point(
                {"interval": interval, "value": {"double_value": value}}
            )
            series.points = [point]
            
            # Write the time series
            self.monitoring_client.create_time_series(
                name=self.project_path, 
                time_series=[series]
            )
            
            self.logger.debug(
                "custom_metric_written",
                metric_name=metric_name,
                value=value,
                labels=labels
            )
            
        except Exception as e:
            self.logger.error(
                "failed_to_write_metric",
                metric_name=metric_name,
                error=str(e)
            )

# Singleton instance
_logger_instance = None

def get_logger(project_id: str = None, service_name: str = "loan-default-prediction") -> GCPLogger:
    """Get singleton logger instance"""
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = GCPLogger(project_id, service_name)
    return _logger_instance

# Utility functions for common logging patterns
def log_prediction_request(loan_id: str, features: dict):
    """Log incoming prediction request"""
    logger = get_logger()
    logger.logger.info(
        "prediction_request_received",
        loan_id=loan_id,
        feature_count=len(features),
        timestamp=datetime.utcnow().isoformat()
    )

def log_prediction_response(loan_id: str, prediction: dict, latency_ms: float):
    """Log prediction response"""
    logger = get_logger()
    logger.logger.info(
        "prediction_response_sent",
        loan_id=loan_id,
        prediction=prediction,
        latency_milliseconds=latency_ms,
        timestamp=datetime.utcnow().isoformat()
    )
    
    # Write latency metric
    logger.write_custom_metric(
        "prediction_latency", 
        latency_ms / 1000.0,  # Convert to seconds
        {"service": "loan-default-prediction"}
    )

def log_batch_processing(batch_size: int, processing_time: float, success_count: int, error_count: int):
    """Log batch processing results"""
    logger = get_logger()
    logger.logger.info(
        "batch_processing_completed",
        batch_size=batch_size,
        processing_time_seconds=processing_time,
        success_count=success_count,
        error_count=error_count,
        success_rate=success_count / batch_size if batch_size > 0 else 0,
        timestamp=datetime.utcnow().isoformat()
    )
    
    # Write batch processing metrics
    logger.write_custom_metric("batch_processing_time", processing_time)
    logger.write_custom_metric("batch_success_rate", success_count / batch_size if batch_size > 0 else 0)

def log_model_health_check(model_version: str, health_status: str, checks: dict):
    """Log model health check results"""
    logger = get_logger()
    logger.logger.info(
        "model_health_check",
        model_version=model_version,
        health_status=health_status,
        checks=checks,
        timestamp=datetime.utcnow().isoformat()
    )

# Export commonly used functions
__all__ = [
    'GCPLogger',
    'get_logger',
    'log_prediction_request',
    'log_prediction_response',
    'log_batch_processing',
    'log_model_health_check'
]