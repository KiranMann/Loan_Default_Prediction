# GCP Setup Instructions for Loan Default Prediction ML Pipeline
# Project: loandefaultprediction-kiran

## Quick Start Guide

### 1. Prerequisites Setup

```bash
# Install Google Cloud SDK
curl https://sdk.cloud.google.com | bash
exec -l $SHELL
gcloud init

# Install kubectl
gcloud components install kubectl

# Install Terraform
brew install terraform  # macOS
# OR download from https://terraform.io/downloads

# Verify installations
gcloud version
kubectl version --client
terraform version
```

### 2. GCP Project Setup

```bash
# Set your project
export PROJECT_ID="loandefaultprediction-kiran"
gcloud config set project $PROJECT_ID

# Enable billing (required for GCP services)
# Visit: https://console.cloud.google.com/billing

# Authenticate
gcloud auth login
gcloud auth application-default login
```

### 3. Quick Deployment

```bash
# Clone/navigate to your project directory
cd /Users/kiranmann/Downloads/Loan_Default_Prediction_Kiran

# Run the complete deployment
./deploy.sh

# OR deploy step by step:
./deploy.sh infrastructure  # Deploy GCP infrastructure
./deploy.sh bigquery       # Setup BigQuery
./deploy.sh docker         # Build and push Docker image
./deploy.sh k8s            # Deploy to Kubernetes
./deploy.sh data           # Upload data
./deploy.sh monitoring     # Setup monitoring
```

### 4. Manual Steps (if needed)

#### 4.1 Enable Required APIs
```bash
gcloud services enable \
  compute.googleapis.com \
  container.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  storage.googleapis.com \
  bigquery.googleapis.com \
  aiplatform.googleapis.com \
  monitoring.googleapis.com \
  logging.googleapis.com
```

#### 4.2 Create Service Account (if Terraform fails)
```bash
gcloud iam service-accounts create ml-pipeline-service \
  --description="ML Pipeline Service Account" \
  --display-name="ML Pipeline Service"

# Grant roles
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:ml-pipeline-service@$PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/storage.admin"

gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:ml-pipeline-service@$PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/bigquery.admin"

gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:ml-pipeline-service@$PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/aiplatform.user"
```

#### 4.3 Create GKE Cluster (if Terraform fails)
```bash
gcloud container clusters create ml-pipeline-cluster \
  --zone=us-central1-a \
  --num-nodes=2 \
  --machine-type=e2-highmem-4 \
  --enable-autoscaling \
  --min-nodes=1 \
  --max-nodes=5 \
  --enable-autorepair \
  --enable-autoupgrade \
  --workload-pool=$PROJECT_ID.svc.id.goog
```

#### 4.4 Create Cloud Storage Buckets (if Terraform fails)
```bash
gsutil mb -p $PROJECT_ID gs://$PROJECT_ID-ml-data
gsutil mb -p $PROJECT_ID gs://$PROJECT_ID-ml-artifacts
```

### 5. Verify Deployment

#### 5.1 Check GKE Deployment
```bash
# Get cluster credentials
gcloud container clusters get-credentials ml-pipeline-cluster --zone=us-central1-a

# Check pods
kubectl get pods -l app=loan-default-prediction

# Check services
kubectl get services

# View logs
kubectl logs -l app=loan-default-prediction -f
```

#### 5.2 Test API Endpoint
```bash
# Port forward to access locally
kubectl port-forward service/loan-default-prediction-service 8080:80

# Test prediction endpoint (in another terminal)
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 25,
    "person_income": 50000,
    "person_home_ownership": "RENT",
    "person_emp_length": 2.0,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 12.5,
    "loan_percent_income": 0.2,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 5
  }'
```

### 6. Access GCP Services

#### 6.1 GCP Console Links
- Main Console: https://console.cloud.google.com/home/dashboard?project=loandefaultprediction-kiran
- GKE Workloads: https://console.cloud.google.com/kubernetes/workload?project=loandefaultprediction-kiran
- Cloud Storage: https://console.cloud.google.com/storage/browser?project=loandefaultprediction-kiran
- BigQuery: https://console.cloud.google.com/bigquery?project=loandefaultprediction-kiran
- Vertex AI: https://console.cloud.google.com/vertex-ai?project=loandefaultprediction-kiran
- Cloud Monitoring: https://console.cloud.google.com/monitoring?project=loandefaultprediction-kiran

#### 6.2 Upload Vertex AI Pipeline
1. Navigate to Vertex AI Pipelines: https://console.cloud.google.com/vertex-ai/pipelines?project=loandefaultprediction-kiran
2. Click "Create Pipeline"
3. Upload the compiled pipeline: `loan_default_prediction_pipeline.json`
4. Configure parameters and run

### 7. Data Upload

```bash
# Upload your datasets
gsutil cp Dataset.csv gs://$PROJECT_ID-ml-data/raw/
gsutil cp processed_data.csv gs://$PROJECT_ID-ml-data/
gsutil cp processed_data_without_best_features.csv gs://$PROJECT_ID-ml-data/

# Verify upload
gsutil ls gs://$PROJECT_ID-ml-data/
```

### 8. BigQuery Data Loading

```bash
# Load data into BigQuery
bq load \
  --source_format=CSV \
  --autodetect \
  loan_default_prediction.loan_predictions \
  gs://$PROJECT_ID-ml-data/processed_data.csv

# Query data
bq query --use_legacy_sql=false \
  "SELECT COUNT(*) as total_records FROM \`$PROJECT_ID.loan_default_prediction.loan_predictions\`"
```

### 9. Monitoring Setup

#### 9.1 View Metrics
```bash
# Check custom metrics
gcloud logging metrics list --filter="name:loan_default_prediction"

# View logs
gcloud logging read "resource.type=k8s_container AND resource.labels.container_name=ml-service" --limit=50
```

#### 9.2 Setup Alerts (manual)
1. Go to Cloud Monitoring: https://console.cloud.google.com/monitoring/alerting?project=loandefaultprediction-kiran
2. Create alert policies based on the Terraform configuration
3. Add notification channels (email, Slack, etc.)

### 10. CI/CD Setup

#### 10.1 Connect Source Repository
```bash
# If using Cloud Source Repositories
gcloud source repos create loan-default-prediction

# Clone and push code
gcloud source repos clone loan-default-prediction
# Copy your files and commit
cd loan-default-prediction
git add .
git commit -m "Initial ML pipeline setup"
git push origin main
```

#### 10.2 Setup Cloud Build Triggers
```bash
# Create build trigger
gcloud builds triggers create github \
  --repo-name=loan-default-prediction \
  --repo-owner=YOUR_GITHUB_USERNAME \
  --branch-pattern="^main$" \
  --build-config=cloudbuild.yaml
```

### 11. Cost Optimization

```bash
# Use preemptible nodes for cost savings
gcloud container node-pools create preemptible-pool \
  --cluster=ml-pipeline-cluster \
  --zone=us-central1-a \
  --preemptible \
  --machine-type=e2-standard-4 \
  --num-nodes=1 \
  --enable-autoscaling \
  --min-nodes=0 \
  --max-nodes=3
```

### 12. Troubleshooting

#### 12.1 Common Issues
```bash
# Check quota limits
gcloud compute project-info describe --project=$PROJECT_ID

# Check API enablement
gcloud services list --enabled

# View detailed logs
kubectl describe pod <pod-name>
kubectl logs <pod-name> -c <container-name>

# Check node resources
kubectl top nodes
kubectl top pods
```

#### 12.2 Cleanup (if needed)
```bash
# Delete GKE cluster
gcloud container clusters delete ml-pipeline-cluster --zone=us-central1-a

# Delete Cloud Storage buckets
gsutil rm -r gs://$PROJECT_ID-ml-data
gsutil rm -r gs://$PROJECT_ID-ml-artifacts

# Delete BigQuery datasets
bq rm -r -f loan_default_prediction

# Delete via Terraform
cd terraform && terraform destroy
```

### 13. Production Considerations

1. **Security**: Setup IAM roles with least privilege
2. **Monitoring**: Configure comprehensive alerting
3. **Backup**: Regular model and data backups
4. **Scaling**: Configure appropriate resource limits
5. **Cost**: Monitor spending with budgets and alerts
6. **Compliance**: Ensure data handling meets requirements

### 14. Next Steps

1. Upload your actual data to Cloud Storage
2. Run the first training pipeline in Vertex AI
3. Configure monitoring dashboards
4. Setup CI/CD with your source repository
5. Configure model serving for production traffic
6. Setup data drift monitoring
7. Implement A/B testing for model versions

For detailed documentation, visit: https://cloud.google.com/docs