variable "project_id" {
  description = "The GCP project ID"
  type        = string
  default     = "loandefaultprediction-kiran"
}

variable "region" {
  description = "The GCP region for resources"
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "The GCP zone for resources"
  type        = string
  default     = "us-central1-a"
}

variable "environment" {
  description = "Environment name (dev, staging, prod)"
  type        = string
  default     = "prod"
}

variable "ml_model_version" {
  description = "Version of the ML model"
  type        = string
  default     = "v1.0.0"
}

variable "docker_image_tag" {
  description = "Tag for Docker images"
  type        = string
  default     = "latest"
}

variable "gke_node_count" {
  description = "Number of nodes in the GKE cluster"
  type        = number
  default     = 2
}

variable "gke_machine_type" {
  description = "Machine type for GKE nodes"
  type        = string
  default     = "e2-highmem-4"
}

variable "enable_monitoring" {
  description = "Enable monitoring and alerting"
  type        = bool
  default     = true
}

variable "enable_autoscaling" {
  description = "Enable autoscaling for GKE cluster"
  type        = bool
  default     = true
}

variable "bigquery_location" {
  description = "Location for BigQuery datasets"
  type        = string
  default     = "US"
}

variable "storage_class" {
  description = "Storage class for Cloud Storage buckets"
  type        = string
  default     = "STANDARD"
}

variable "notification_email" {
  description = "Email for monitoring alerts"
  type        = string
  default     = ""
}

variable "scheduled_retrain_cron" {
  description = "Cron schedule for model retraining"
  type        = string
  default     = "0 0 1 * *"  # First day of every month
}

variable "model_accuracy_threshold" {
  description = "Threshold for model accuracy alerts"
  type        = number
  default     = 0.8
}

variable "data_retention_days" {
  description = "Number of days to retain data in storage"
  type        = number
  default     = 365
}

variable "enable_preemptible_nodes" {
  description = "Use preemptible nodes for cost optimization"
  type        = bool
  default     = true
}

variable "disk_size_gb" {
  description = "Disk size for GKE nodes in GB"
  type        = number
  default     = 100
}

variable "min_node_count" {
  description = "Minimum number of nodes for autoscaling"
  type        = number
  default     = 1
}

variable "max_node_count" {
  description = "Maximum number of nodes for autoscaling"
  type        = number
  default     = 5
}

variable "mlflow_db_password" {
  description = "Password for MLflow database user"
  type        = string
  default     = "mlflow_secure_password_123"
  sensitive   = true
}

variable "enable_mlflow" {
  description = "Enable MLflow experiment tracking"
  type        = bool
  default     = true
}