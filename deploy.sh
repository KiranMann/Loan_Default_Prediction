#!/bin/bash

# Deployment script for Loan Default Prediction ML Pipeline on GCP
# Project: loandefaultprediction-kiran

set -e

# Configuration
PROJECT_ID="loandefaultprediction-kiran"
REGION="us-central1"
ZONE="us-central1-a"
CLUSTER_NAME="ml-pipeline-cluster"
SERVICE_NAME="loan-default-prediction"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Utility functions
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check if gcloud is installed
    if ! command -v gcloud &> /dev/null; then
        log_error "gcloud CLI is not installed. Please install it first."
        exit 1
    fi
    
    # Check if kubectl is installed
    if ! command -v kubectl &> /dev/null; then
        log_error "kubectl is not installed. Please install it first."
        exit 1
    fi
    
    # Check if terraform is installed
    if ! command -v terraform &> /dev/null; then
        log_error "Terraform is not installed. Please install it first."
        exit 1
    fi
    
    # Check if Docker is installed
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install it first."
        exit 1
    fi
    
    log_info "All prerequisites are installed."
}

# Authenticate with GCP
authenticate_gcp() {
    log_info "Authenticating with GCP..."
    
    # Set the project
    gcloud config set project $PROJECT_ID
    
    # Authenticate docker for GCR
    gcloud auth configure-docker
    
    log_info "GCP authentication completed."
}

# Deploy infrastructure with Terraform
deploy_infrastructure() {
    log_info "Deploying infrastructure with Terraform..."
    
    cd terraform
    
    # Initialize Terraform
    terraform init
    
    # Plan the deployment
    terraform plan -var="project_id=$PROJECT_ID" -var="region=$REGION" -var="zone=$ZONE"
    
    # Apply the configuration
    terraform apply -var="project_id=$PROJECT_ID" -var="region=$REGION" -var="zone=$ZONE" -auto-approve
    
    cd ..
    
    log_info "Infrastructure deployment completed."
}

# Setup BigQuery datasets and tables
setup_bigquery() {
    log_info "Setting up BigQuery datasets and tables..."
    
    # Create BigQuery dataset and tables
    bq query --use_legacy_sql=false --project_id=$PROJECT_ID < bigquery/sql/create_tables.sql
    
    log_info "BigQuery setup completed."
}

# Build and push Docker image
build_and_push_image() {
    log_info "Building and pushing Docker image..."
    
    # Build the Docker image
    docker build -t gcr.io/$PROJECT_ID/$SERVICE_NAME:latest .
    
    # Push to Google Container Registry
    docker push gcr.io/$PROJECT_ID/$SERVICE_NAME:latest
    
    log_info "Docker image built and pushed successfully."
}

# Deploy to Google Kubernetes Engine
deploy_to_gke() {
    log_info "Deploying to Google Kubernetes Engine..."
    
    # Get GKE cluster credentials
    gcloud container clusters get-credentials $CLUSTER_NAME --zone=$ZONE --project=$PROJECT_ID
    
    # Apply Kubernetes manifests
    kubectl apply -f k8s/
    
    # Wait for main deployment to be ready
    kubectl rollout status deployment/$SERVICE_NAME --timeout=300s
    
    # Wait for MLflow server to be ready
    kubectl rollout status deployment/mlflow-server --timeout=300s
    
    log_info "Deployment to GKE completed."
}

# Setup MLflow tracking server
setup_mlflow() {
    log_info "Setting up MLflow tracking server..."
    
    # Create MLflow secrets
    kubectl create secret generic mlflow-secrets \
        --from-literal=db-password="mlflow_secure_password_123" \
        --from-literal=db-host="$PROJECT_ID:$REGION:mlflow-backend-db" \
        --dry-run=client -o yaml | kubectl apply -f -
    
    # Apply MLflow server configuration
    kubectl apply -f k8s/mlflow-server.yaml
    
    # Wait for MLflow to be ready
    kubectl wait --for=condition=available --timeout=300s deployment/mlflow-server
    
    log_info "MLflow tracking server setup completed."
    
    # Display MLflow access information
    echo ""
    echo "=== MLFLOW ACCESS ==="
    echo "To access MLflow UI locally:"
    echo "kubectl port-forward service/mlflow-server-service 5000:5000"
    echo "Then visit: http://localhost:5000"
    echo ""
}

# Deploy Vertex AI pipeline
deploy_vertex_ai_pipeline() {
    log_info "Deploying Vertex AI pipeline..."
    
    # Compile the pipeline
    python vertex_ai/pipeline.py
    
    # Upload pipeline to Vertex AI (manual step - instructions provided)
    log_info "Pipeline compiled. Upload 'loan_default_prediction_pipeline.json' to Vertex AI Pipelines in the GCP console."
    log_info "Navigate to: https://console.cloud.google.com/vertex-ai/pipelines?project=$PROJECT_ID"
    
    log_info "Vertex AI pipeline setup completed."
}

# Setup monitoring and alerting
setup_monitoring() {
    log_info "Setting up monitoring and alerting..."
    
    # Apply monitoring configuration
    cd monitoring
    terraform init
    terraform apply -var="project_id=$PROJECT_ID" -auto-approve
    cd ..
    
    log_info "Monitoring and alerting setup completed."
}

# Upload sample data to Cloud Storage
upload_sample_data() {
    log_info "Uploading sample data to Cloud Storage..."
    
    # Create buckets if they don't exist
    gsutil mb -p $PROJECT_ID gs://$PROJECT_ID-ml-data || true
    gsutil mb -p $PROJECT_ID-ml-artifacts gs://$PROJECT_ID-ml-artifacts || true
    
    # Upload processed data
    if [ -f "processed_data.csv" ]; then
        gsutil cp processed_data.csv gs://$PROJECT_ID-ml-data/
        log_info "Uploaded processed_data.csv to Cloud Storage"
    else
        log_warn "processed_data.csv not found. Please upload your data manually."
    fi
    
    # Upload original dataset if available
    if [ -f "Dataset.csv" ]; then
        gsutil cp Dataset.csv gs://$PROJECT_ID-ml-data/raw/
        log_info "Uploaded Dataset.csv to Cloud Storage"
    fi
    
    log_info "Data upload completed."
}

# Verify deployment
verify_deployment() {
    log_info "Verifying deployment..."
    
    # Check if pods are running
    kubectl get pods -l app=$SERVICE_NAME
    
    # Check if service is accessible
    kubectl get service $SERVICE_NAME-service
    
    # Get external IP (if load balancer)
    EXTERNAL_IP=$(kubectl get service $SERVICE_NAME-service -o jsonpath='{.status.loadBalancer.ingress[0].ip}')
    if [ ! -z "$EXTERNAL_IP" ]; then
        log_info "Service is accessible at: http://$EXTERNAL_IP"
    else
        log_info "Service is running internally. Use kubectl port-forward to access."
    fi
    
    log_info "Deployment verification completed."
}

# Display next steps
show_next_steps() {
    log_info "Deployment completed successfully!"
    echo ""
    echo "=== NEXT STEPS ==="
    echo "1. Access the GCP Console: https://console.cloud.google.com/home/dashboard?project=$PROJECT_ID"
    echo "2. View GKE workloads: https://console.cloud.google.com/kubernetes/workload?project=$PROJECT_ID"
    echo "3. Monitor with Cloud Monitoring: https://console.cloud.google.com/monitoring?project=$PROJECT_ID"
    echo "4. View BigQuery datasets: https://console.cloud.google.com/bigquery?project=$PROJECT_ID"
    echo "5. Upload Vertex AI pipeline: https://console.cloud.google.com/vertex-ai/pipelines?project=$PROJECT_ID"
    echo ""
    echo "=== USEFUL COMMANDS ==="
    echo "# View pods:"
    echo "kubectl get pods -l app=$SERVICE_NAME"
    echo ""
    echo "# View logs:"
    echo "kubectl logs -l app=$SERVICE_NAME -f"
    echo ""
    echo "# Port forward to access service locally:"
    echo "kubectl port-forward service/$SERVICE_NAME-service 8080:80"
    echo ""
    echo "# Trigger a manual pipeline run:"
    echo "gcloud ai custom-jobs create --region=$REGION --config=vertex_ai/training_job.yaml"
    echo ""
}

# Main deployment function
main() {
    log_info "Starting deployment of Loan Default Prediction ML Pipeline"
    log_info "Project: $PROJECT_ID"
    log_info "Region: $REGION"
    log_info "Cluster: $CLUSTER_NAME"
    echo ""
    
    # Ask for confirmation
    read -p "Do you want to proceed with the deployment? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        log_info "Deployment cancelled."
        exit 0
    fi
    
    # Run deployment steps
    check_prerequisites
    authenticate_gcp
    deploy_infrastructure
    setup_bigquery
    build_and_push_image
    deploy_to_gke
    setup_mlflow
    upload_sample_data
    deploy_vertex_ai_pipeline
    setup_monitoring
    verify_deployment
    show_next_steps
}

# Handle script arguments
case "${1:-deploy}" in
    "deploy")
        main
        ;;
    "infrastructure")
        check_prerequisites
        authenticate_gcp
        deploy_infrastructure
        ;;
    "bigquery")
        setup_bigquery
        ;;
    "docker")
        build_and_push_image
        ;;
    "k8s")
        deploy_to_gke
        ;;
    "data")
        upload_sample_data
        ;;
    "monitoring")
        setup_monitoring
        ;;
    "verify")
        verify_deployment
        ;;
    "help")
        echo "Usage: $0 [command]"
        echo "Commands:"
        echo "  deploy        - Full deployment (default)"
        echo "  infrastructure - Deploy infrastructure only"
        echo "  bigquery      - Setup BigQuery only"
        echo "  docker        - Build and push Docker image only"
        echo "  k8s           - Deploy to Kubernetes only"
        echo "  data          - Upload data only"
        echo "  monitoring    - Setup monitoring only"
        echo "  verify        - Verify deployment only"
        echo "  help          - Show this help message"
        ;;
    *)
        log_error "Unknown command: $1"
        echo "Use '$0 help' for available commands."
        exit 1
        ;;
esac