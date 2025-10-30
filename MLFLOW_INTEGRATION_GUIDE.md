# MLflow Integration Guide
# Loan Default Prediction ML Pipeline

## Overview

This guide covers the complete MLflow integration for experiment tracking, model registry, and deployment management in your loan default prediction ML pipeline.

## MLflow Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   ML Pipeline   │───▶│   MLflow Server  │───▶│  Model Registry │
│   Components    │    │    (GKE Pod)     │    │   (Cloud SQL)   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │  Artifact Store │
                       │   (GCS Bucket)  │
                       └─────────────────┘
```

## Components

### 1. MLflow Tracking Server
- **Backend Store**: PostgreSQL on Cloud SQL
- **Artifact Store**: Google Cloud Storage
- **Deployment**: Kubernetes pod on GKE
- **Access**: Internal cluster service + optional Ingress

### 2. Experiment Tracking
- **Automatic logging** in all ML pipeline components
- **Metrics tracking**: Training/validation metrics, model performance
- **Parameter logging**: Hyperparameters, configuration settings
- **Artifact storage**: Models, plots, feature importance, reports

### 3. Model Registry
- **Version management**: Automatic model versioning
- **Stage transitions**: Development → Staging → Production
- **Model metadata**: Performance metrics, training details
- **Deployment tracking**: Model deployment history

## Setup Instructions

### Step 1: Deploy MLflow Infrastructure

```bash
# Deploy MLflow server and dependencies
kubectl apply -f k8s/mlflow-server.yaml

# Verify deployment
kubectl get pods -l app=mlflow-server
kubectl get svc mlflow-server-service
```

### Step 2: Configure MLflow Tracking

```python
# In your ML code
from modules.mlflow_tracking import get_global_tracker

# Initialize tracker
tracker = get_global_tracker()

# Start experiment run
run_id = tracker.start_run(
    run_name="loan_default_experiment",
    tags={"environment": "production", "model_type": "gradient_boosting"}
)

# Log metrics, parameters, and artifacts
tracker.log_model_training_metrics(
    model=trained_model,
    train_metrics=train_metrics,
    validation_metrics=val_metrics,
    hyperparameters=hyperparameters,
    training_time=training_time
)

# End run
tracker.end_run()
```

### Step 3: Access MLflow UI

```bash
# Port forward to access MLflow UI locally
kubectl port-forward service/mlflow-server-service 5000:5000

# Access at http://localhost:5000
```

## Integration Points

### Data Processing Module
- Logs data shapes, processing time, missing values handled
- Tracks data quality metrics and validation results

### Feature Engineering Module  
- Logs feature selection methods and selected features
- Tracks feature importance scores and dimensionality reduction

### Model Training Module
- Comprehensive training metrics logging
- Hyperparameter tracking and cross-validation scores
- Model artifacts and training duration

### Model Evaluation Module
- Performance metrics on test data
- Confusion matrices, ROC curves, precision-recall curves
- Feature importance and model explainability plots

### Model Monitoring Module
- Data drift detection scores
- Performance degradation monitoring
- Alert status and monitoring windows

## Experiment Organization

### Experiments Structure
```
loan_default_prediction/
├── data_processing_experiments/
├── feature_engineering_experiments/
├── model_training_experiments/
├── hyperparameter_tuning_experiments/
└── model_evaluation_experiments/
```

### Run Naming Convention
- `{component}_{date}_{time}_{description}`
- Example: `training_20251030_143022_gradient_boosting_undersampling`

### Tags Usage
- `pipeline_stage`: data_processing, feature_engineering, training, evaluation
- `model_type`: gradient_boosting, random_forest, logistic_regression
- `sampling_strategy`: undersampling, oversampling, smote
- `environment`: development, staging, production
- `experiment_type`: hyperparameter_tuning, cross_validation, baseline

## Model Registry Workflow

### 1. Model Registration
```python
# Register model after training
model_version = tracker.register_model(
    model_name="loan_default_gradient_boosting",
    stage="Staging",
    description="Gradient Boosting with undersampling - F1: 0.85"
)
```

### 2. Stage Transitions
```python
# Promote to production
from mlflow.tracking import MlflowClient

client = MlflowClient()
client.transition_model_version_stage(
    name="loan_default_gradient_boosting",
    version=model_version,
    stage="Production"
)
```

### 3. Model Deployment
```python
# Load production model
import mlflow.sklearn

model_uri = "models:/loan_default_gradient_boosting/Production"
loaded_model = mlflow.sklearn.load_model(model_uri)
```

## Monitoring and Alerting

### MLflow Metrics in Cloud Monitoring
- Track experiment success/failure rates
- Monitor model registry updates
- Alert on training failures or performance degradation

### Custom Metrics
```python
# Write custom metrics to Cloud Monitoring
tracker.write_custom_metric(
    "model_accuracy", 
    accuracy_value,
    {"model_version": "v1.2.3", "stage": "production"}
)
```

## Best Practices

### 1. Experiment Naming
- Use descriptive, consistent naming conventions
- Include key parameters in run names
- Tag runs with relevant metadata

### 2. Parameter Logging
- Log all hyperparameters, even defaults
- Include data preprocessing parameters
- Track infrastructure settings (CPU, memory)

### 3. Artifact Management
- Save model artifacts with descriptive names
- Include evaluation plots and reports
- Store feature importance and model explanations

### 4. Model Lifecycle
- Always start in "Staging" stage
- Require explicit promotion to "Production"
- Archive old model versions appropriately

### 5. Collaboration
- Use consistent experiment naming across team
- Document experiment objectives in descriptions
- Share findings through MLflow UI comments

## Troubleshooting

### Common Issues

1. **MLflow Server Not Accessible**
   ```bash
   kubectl logs deployment/mlflow-server
   kubectl describe pod -l app=mlflow-server
   ```

2. **Database Connection Issues**
   ```bash
   kubectl get secret mlflow-secrets -o yaml
   # Check database connectivity
   ```

3. **GCS Artifact Storage Issues**
   ```bash
   # Check service account permissions
   kubectl describe serviceaccount ml-pipeline-workload-identity
   ```

### Configuration Verification
```python
import mlflow
print(f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")
print(f"MLflow Experiment: {mlflow.get_experiment_by_name('loan_default_prediction')}")
```

## Security Considerations

### Access Control
- MLflow UI accessible only within cluster by default
- Use Ingress with authentication for external access
- Service account with minimal required permissions

### Data Privacy
- Artifact encryption in transit and at rest
- Sensitive data exclusion from logging
- Regular access audit and review

## Performance Optimization

### Efficient Logging
- Batch parameter and metric logging when possible
- Use appropriate data types for metrics
- Avoid logging large objects as parameters

### Storage Management
- Configure artifact retention policies
- Clean up old experiment runs periodically
- Use GCS lifecycle policies for cost optimization

## Backup and Recovery

### Database Backup
- Cloud SQL automated backups enabled
- Point-in-time recovery available
- Regular backup testing

### Artifact Backup
- GCS versioning enabled
- Cross-region replication for critical artifacts
- Backup verification procedures

This MLflow integration provides comprehensive experiment tracking and model management for your loan default prediction ML pipeline, enabling reproducible experiments and streamlined model deployment.