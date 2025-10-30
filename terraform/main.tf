terraform {
  required_version = ">= 1.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
    google-beta = {
      source  = "hashicorp/google-beta"
      version = "~> 5.0"
    }
  }
}

# Configure the Google Cloud Provider
provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}

provider "google-beta" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}

# Enable required APIs
resource "google_project_service" "required_apis" {
  for_each = toset([
    "compute.googleapis.com",
    "container.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "storage.googleapis.com",
    "bigquery.googleapis.com",
    "aiplatform.googleapis.com",
    "monitoring.googleapis.com",
    "logging.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "iam.googleapis.com",
    "secretmanager.googleapis.com",
    "cloudscheduler.googleapis.com",
    "pubsub.googleapis.com"
  ])

  service = each.value
  project = var.project_id

  disable_on_destroy = false
}

# Create service account for ML pipeline
resource "google_service_account" "ml_pipeline_sa" {
  account_id   = "ml-pipeline-service"
  display_name = "ML Pipeline Service Account"
  description  = "Service account for loan default prediction ML pipeline"
  project      = var.project_id
}

# Grant necessary IAM roles to service account
resource "google_project_iam_member" "ml_pipeline_roles" {
  for_each = toset([
    "roles/storage.admin",
    "roles/bigquery.admin",
    "roles/aiplatform.user",
    "roles/container.developer",
    "roles/cloudbuild.builds.editor",
    "roles/monitoring.editor",
    "roles/logging.logWriter",
    "roles/secretmanager.secretAccessor",
    "roles/pubsub.editor"
  ])

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.ml_pipeline_sa.email}"
}

# Create service account key
resource "google_service_account_key" "ml_pipeline_key" {
  service_account_id = google_service_account.ml_pipeline_sa.name
  public_key_type    = "TYPE_X509_PEM_FILE"
}

# Cloud Storage bucket for ML artifacts
resource "google_storage_bucket" "ml_artifacts" {
  name     = "${var.project_id}-ml-artifacts"
  location = var.region
  project  = var.project_id

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 90
    }
    action {
      type = "Delete"
    }
  }

  labels = {
    environment = var.environment
    purpose     = "ml-artifacts"
    project     = "loan-default-prediction"
  }
}

# Cloud Storage bucket for data
resource "google_storage_bucket" "ml_data" {
  name     = "${var.project_id}-ml-data"
  location = var.region
  project  = var.project_id

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 365
    }
    action {
      type = "Delete"
    }
  }

  labels = {
    environment = var.environment
    purpose     = "ml-data"
    project     = "loan-default-prediction"
  }
}

# BigQuery dataset for ML data
resource "google_bigquery_dataset" "loan_default_dataset" {
  dataset_id  = "loan_default_prediction"
  project     = var.project_id
  location    = var.region
  description = "Dataset for loan default prediction ML pipeline"

  labels = {
    environment = var.environment
    purpose     = "ml-data"
    project     = "loan-default-prediction"
  }

  access {
    role          = "OWNER"
    user_by_email = google_service_account.ml_pipeline_sa.email
  }

  delete_contents_on_destroy = false
}

# Artifact Registry for Docker images
resource "google_artifact_registry_repository" "ml_images" {
  provider = google-beta
  
  location      = var.region
  project       = var.project_id
  repository_id = "ml-pipeline-images"
  description   = "Docker repository for ML pipeline images"
  format        = "DOCKER"

  labels = {
    environment = var.environment
    purpose     = "ml-containers"
    project     = "loan-default-prediction"
  }
}

# GKE cluster for ML workloads
resource "google_container_cluster" "ml_cluster" {
  name     = "ml-pipeline-cluster"
  location = var.zone
  project  = var.project_id

  # We can't create a cluster with no node pool defined, but we want to only use
  # separately managed node pools. So we create the smallest possible default
  # node pool and immediately delete it.
  remove_default_node_pool = true
  initial_node_count       = 1

  network    = "default"
  subnetwork = "default"

  # Enable necessary features
  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }

  addons_config {
    horizontal_pod_autoscaling {
      disabled = false
    }
    network_policy_config {
      disabled = false
    }
  }

  network_policy {
    enabled = true
  }

  logging_config {
    enable_components = ["SYSTEM_COMPONENTS", "WORKLOADS"]
  }

  monitoring_config {
    enable_components = ["SYSTEM_COMPONENTS"]
  }
}

# Node pool for ML workloads
resource "google_container_node_pool" "ml_nodes" {
  name       = "ml-node-pool"
  location   = var.zone
  cluster    = google_container_cluster.ml_cluster.name
  project    = var.project_id
  node_count = 2

  node_config {
    preemptible  = true
    machine_type = "e2-highmem-4"
    disk_size_gb = 100
    disk_type    = "pd-ssd"

    # Google recommends custom service accounts that have cloud-platform scope and permissions granted via IAM Roles.
    service_account = google_service_account.ml_pipeline_sa.email
    oauth_scopes = [
      "https://www.googleapis.com/auth/cloud-platform"
    ]

    labels = {
      environment = var.environment
      purpose     = "ml-workloads"
      project     = "loan-default-prediction"
    }

    workload_metadata_config {
      mode = "GKE_METADATA"
    }
  }

  autoscaling {
    min_node_count = 1
    max_node_count = 5
  }

  management {
    auto_repair  = true
    auto_upgrade = true
  }
}

# Pub/Sub topic for ML pipeline events
resource "google_pubsub_topic" "ml_pipeline_events" {
  name    = "ml-pipeline-events"
  project = var.project_id

  labels = {
    environment = var.environment
    purpose     = "ml-events"
    project     = "loan-default-prediction"
  }
}

# Pub/Sub subscription for ML pipeline events
resource "google_pubsub_subscription" "ml_pipeline_subscription" {
  name    = "ml-pipeline-subscription"
  topic   = google_pubsub_topic.ml_pipeline_events.name
  project = var.project_id

  # 20 minutes
  message_retention_duration = "1200s"
  retain_acked_messages      = true

  ack_deadline_seconds = 20

  expiration_policy {
    ttl = "300000.5s"
  }

  retry_policy {
    minimum_backoff = "10s"
  }

  enable_message_ordering = false
}

# Secret Manager secret for sensitive configuration
resource "google_secret_manager_secret" "ml_config" {
  secret_id = "ml-pipeline-config"
  project   = var.project_id

  replication {
    automatic = true
  }

  labels = {
    environment = var.environment
    purpose     = "ml-config"
    project     = "loan-default-prediction"
  }
}

# Cloud Scheduler job for automated retraining
resource "google_cloud_scheduler_job" "retrain_job" {
  name        = "ml-retrain-job"
  description = "Trigger ML model retraining monthly"
  schedule    = "0 0 1 * *"  # First day of every month at midnight
  time_zone   = "UTC"
  project     = var.project_id
  region      = var.region

  pubsub_target {
    topic_name = google_pubsub_topic.ml_pipeline_events.id
    data       = base64encode(jsonencode({
      event_type = "retrain_trigger"
      timestamp  = timestamp()
      project_id = var.project_id
    }))
  }
}

# Cloud Function for processing pipeline events (optional)
resource "google_storage_bucket" "function_source" {
  name     = "${var.project_id}-function-source"
  location = var.region
  project  = var.project_id

  labels = {
    environment = var.environment
    purpose     = "function-source"
    project     = "loan-default-prediction"
  }
}

# MLflow Storage Bucket
resource "google_storage_bucket" "mlflow_artifacts" {
  name     = "${var.project_id}-mlflow-artifacts"
  location = var.region
  project  = var.project_id

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 180
    }
    action {
      type = "Delete"
    }
  }

  labels = {
    environment = var.environment
    purpose     = "mlflow-artifacts"
    project     = "loan-default-prediction"
  }
}

# Cloud SQL instance for MLflow backend store
resource "google_sql_database_instance" "mlflow_db" {
  name             = "mlflow-backend-db"
  database_version = "POSTGRES_14"
  region           = var.region
  project          = var.project_id

  settings {
    tier = "db-f1-micro"
    
    backup_configuration {
      enabled    = true
      start_time = "02:00"
    }

    ip_configuration {
      ipv4_enabled    = true
      authorized_networks {
        name  = "allow-all"
        value = "0.0.0.0/0"
      }
    }

    database_flags {
      name  = "log_checkpoints"
      value = "on"
    }
  }

  deletion_protection = false
}

# MLflow database
resource "google_sql_database" "mlflow_database" {
  name     = "mlflow"
  instance = google_sql_database_instance.mlflow_db.name
  project  = var.project_id
}

# MLflow database user
resource "google_sql_user" "mlflow_user" {
  name     = "mlflow"
  instance = google_sql_database_instance.mlflow_db.name
  password = var.mlflow_db_password
  project  = var.project_id
}

# Secret for MLflow database connection
resource "google_secret_manager_secret" "mlflow_db_connection" {
  secret_id = "mlflow-db-connection"
  project   = var.project_id

  replication {
    automatic = true
  }

  labels = {
    environment = var.environment
    purpose     = "mlflow-config"
    project     = "loan-default-prediction"
  }
}

# Secret version for MLflow database connection
resource "google_secret_manager_secret_version" "mlflow_db_connection_version" {
  secret      = google_secret_manager_secret.mlflow_db_connection.id
  secret_data = "postgresql://${google_sql_user.mlflow_user.name}:${var.mlflow_db_password}@${google_sql_database_instance.mlflow_db.connection_name}/${google_sql_database.mlflow_database.name}"
}

# Monitoring - Alert policy for model performance
resource "google_monitoring_alert_policy" "model_performance" {
  display_name = "ML Model Performance Alert"
  project      = var.project_id
  
  conditions {
    display_name = "Model accuracy drop"
    
    condition_threshold {
      filter          = "resource.type=\"gce_instance\" AND metric.type=\"custom.googleapis.com/ml/model_accuracy\""
      duration        = "300s"
      comparison      = "COMPARISON_LESS_THAN"
      threshold_value = 0.8
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_MEAN"
      }
    }
  }

  notification_channels = []  # Add notification channels as needed

  alert_strategy {
    auto_close = "1800s"
  }
}

# Outputs
output "project_id" {
  description = "GCP Project ID"
  value       = var.project_id
}

output "ml_service_account_email" {
  description = "Email of the ML pipeline service account"
  value       = google_service_account.ml_pipeline_sa.email
}

output "gke_cluster_name" {
  description = "Name of the GKE cluster"
  value       = google_container_cluster.ml_cluster.name
}

output "artifact_registry_repo" {
  description = "Artifact Registry repository for ML images"
  value       = google_artifact_registry_repository.ml_images.name
}

output "ml_artifacts_bucket" {
  description = "Cloud Storage bucket for ML artifacts"
  value       = google_storage_bucket.ml_artifacts.name
}

output "ml_data_bucket" {
  description = "Cloud Storage bucket for ML data"
  value       = google_storage_bucket.ml_data.name
}

output "bigquery_dataset" {
  description = "BigQuery dataset for ML data"
  value       = google_bigquery_dataset.loan_default_dataset.dataset_id
}

output "mlflow_artifacts_bucket" {
  description = "Cloud Storage bucket for MLflow artifacts"
  value       = google_storage_bucket.mlflow_artifacts.name
}

output "mlflow_db_connection_name" {
  description = "MLflow database connection name"
  value       = google_sql_database_instance.mlflow_db.connection_name
}

output "mlflow_db_public_ip" {
  description = "MLflow database public IP"
  value       = google_sql_database_instance.mlflow_db.public_ip_address
}