# Cloud Monitoring Alert Policies for Loan Default Prediction ML Pipeline

# 1. Model Performance Alert
resource "google_monitoring_alert_policy" "model_accuracy_drop" {
  display_name = "ML Model Accuracy Drop - Loan Default Prediction"
  project      = "loandefaultprediction-kiran"
  
  conditions {
    display_name = "Model accuracy below threshold"
    
    condition_threshold {
      filter          = "resource.type=\"gce_instance\" AND metric.type=\"custom.googleapis.com/ml/model_accuracy\""
      duration        = "300s"
      comparison      = "COMPARISON_LESS_THAN"
      threshold_value = 0.8
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_MEAN"
        cross_series_reducer = "REDUCE_MEAN"
        group_by_fields = ["resource.label.instance_id"]
      }
    }
  }

  alert_strategy {
    auto_close = "1800s"
  }

  notification_channels = []

  documentation {
    content = "Model accuracy has dropped below 80%. This may indicate model drift or data quality issues. Check the model monitoring dashboard and consider retraining."
    mime_type = "text/markdown"
  }
}

# 2. High Error Rate Alert
resource "google_monitoring_alert_policy" "high_error_rate" {
  display_name = "High Prediction Error Rate - Loan Default Prediction"
  project      = "loandefaultprediction-kiran"
  
  conditions {
    display_name = "High error rate in predictions"
    
    condition_threshold {
      filter          = "resource.type=\"k8s_container\" AND resource.label.container_name=\"ml-service\" AND metric.type=\"logging.googleapis.com/user/prediction_errors\""
      duration        = "300s"
      comparison      = "COMPARISON_GREATER_THAN"
      threshold_value = 0.1
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_RATE"
        cross_series_reducer = "REDUCE_SUM"
      }
    }
  }

  alert_strategy {
    auto_close = "600s"
  }

  notification_channels = []

  documentation {
    content = "High error rate detected in ML predictions. Check application logs and model health."
    mime_type = "text/markdown"
  }
}

# 3. Data Drift Alert
resource "google_monitoring_alert_policy" "data_drift_detected" {
  display_name = "Data Drift Detected - Loan Default Prediction"
  project      = "loandefaultprediction-kiran"
  
  conditions {
    display_name = "Significant data drift detected"
    
    condition_threshold {
      filter          = "resource.type=\"global\" AND metric.type=\"custom.googleapis.com/ml/data_drift_score\""
      duration        = "900s"
      comparison      = "COMPARISON_GREATER_THAN"
      threshold_value = 0.05
      
      aggregations {
        alignment_period   = "300s"
        per_series_aligner = "ALIGN_MEAN"
      }
    }
  }

  alert_strategy {
    auto_close = "3600s"
  }

  notification_channels = []

  documentation {
    content = "Significant data drift detected. The input data distribution has changed compared to training data. Consider model retraining."
    mime_type = "text/markdown"
  }
}

# 4. High Latency Alert
resource "google_monitoring_alert_policy" "high_prediction_latency" {
  display_name = "High Prediction Latency - Loan Default Prediction"
  project      = "loandefaultprediction-kiran"
  
  conditions {
    display_name = "High prediction latency"
    
    condition_threshold {
      filter          = "resource.type=\"k8s_container\" AND resource.label.container_name=\"ml-service\" AND metric.type=\"custom.googleapis.com/ml/prediction_latency\""
      duration        = "300s"
      comparison      = "COMPARISON_GREATER_THAN"
      threshold_value = 2.0
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_PERCENTILE_95"
        cross_series_reducer = "REDUCE_MEAN"
        group_by_fields = ["resource.label.pod_name"]
      }
    }
  }

  alert_strategy {
    auto_close = "600s"
  }

  notification_channels = []

  documentation {
    content = "Prediction latency is high (>2s at 95th percentile). Check resource usage and scaling."
    mime_type = "text/markdown"
  }
}

# 5. BigQuery Job Failures
resource "google_monitoring_alert_policy" "bigquery_job_failures" {
  display_name = "BigQuery Job Failures - Loan Default Prediction"
  project      = "loandefaultprediction-kiran"
  
  conditions {
    display_name = "BigQuery job failures"
    
    condition_threshold {
      filter          = "resource.type=\"bigquery_project\" AND metric.type=\"bigquery.googleapis.com/job/num_failed_jobs\""
      duration        = "300s"
      comparison      = "COMPARISON_GREATER_THAN"
      threshold_value = 0
      
      aggregations {
        alignment_period   = "300s"
        per_series_aligner = "ALIGN_RATE"
        cross_series_reducer = "REDUCE_SUM"
      }
    }
  }

  alert_strategy {
    auto_close = "600s"
  }

  notification_channels = []

  documentation {
    content = "BigQuery jobs are failing. Check data pipeline integrity and query syntax."
    mime_type = "text/markdown"
  }
}

# 6. Cloud Storage Access Errors
resource "google_monitoring_alert_policy" "gcs_access_errors" {
  display_name = "GCS Access Errors - Loan Default Prediction"
  project      = "loandefaultprediction-kiran"
  
  conditions {
    display_name = "High GCS access errors"
    
    condition_threshold {
      filter          = "resource.type=\"gcs_bucket\" AND metric.type=\"storage.googleapis.com/api/request_count\" AND metric.label.response_code!=\"200\""
      duration        = "300s"
      comparison      = "COMPARISON_GREATER_THAN"
      threshold_value = 10
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_RATE"
        cross_series_reducer = "REDUCE_SUM"
        group_by_fields = ["resource.label.bucket_name"]
      }
    }
  }

  alert_strategy {
    auto_close = "600s"
  }

  notification_channels = []

  documentation {
    content = "High number of GCS access errors. Check bucket permissions and network connectivity."
    mime_type = "text/markdown"
  }
}

# 7. Vertex AI Pipeline Failures
resource "google_monitoring_alert_policy" "vertex_ai_pipeline_failures" {
  display_name = "Vertex AI Pipeline Failures - Loan Default Prediction"
  project      = "loandefaultprediction-kiran"
  
  conditions {
    display_name = "Vertex AI pipeline failures"
    
    condition_threshold {
      filter          = "resource.type=\"aiplatform.googleapis.com/PipelineJob\" AND metric.type=\"aiplatform.googleapis.com/pipeline_job/failed_runs\""
      duration        = "60s"
      comparison      = "COMPARISON_GREATER_THAN"
      threshold_value = 0
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_RATE"
        cross_series_reducer = "REDUCE_SUM"
      }
    }
  }

  alert_strategy {
    auto_close = "1800s"
  }

  notification_channels = []

  documentation {
    content = "Vertex AI pipeline execution has failed. Check pipeline logs and component configurations."
    mime_type = "text/markdown"
  }
}

# 8. Resource Utilization Alert
resource "google_monitoring_alert_policy" "high_resource_utilization" {
  display_name = "High Resource Utilization - Loan Default Prediction"
  project      = "loandefaultprediction-kiran"
  
  conditions {
    display_name = "High CPU utilization"
    
    condition_threshold {
      filter          = "resource.type=\"k8s_container\" AND resource.label.container_name=\"ml-service\" AND metric.type=\"kubernetes.io/container/cpu/core_usage_time\""
      duration        = "300s"
      comparison      = "COMPARISON_GREATER_THAN"
      threshold_value = 0.8
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_RATE"
        cross_series_reducer = "REDUCE_MEAN"
        group_by_fields = ["resource.label.pod_name"]
      }
    }
  }

  conditions {
    display_name = "High memory utilization"
    
    condition_threshold {
      filter          = "resource.type=\"k8s_container\" AND resource.label.container_name=\"ml-service\" AND metric.type=\"kubernetes.io/container/memory/used_bytes\""
      duration        = "300s"
      comparison      = "COMPARISON_GREATER_THAN"
      threshold_value = 1610612736  # 1.5GB in bytes
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_MEAN"
        cross_series_reducer = "REDUCE_MEAN"
        group_by_fields = ["resource.label.pod_name"]
      }
    }
  }

  combiner = "OR"

  alert_strategy {
    auto_close = "900s"
  }

  notification_channels = []

  documentation {
    content = "High resource utilization detected. Consider scaling up resources or optimizing the application."
    mime_type = "text/markdown"
  }
}