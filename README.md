# Loan Default Prediction - End-to-End ML Pipeline

A comprehensive machine learning pipeline for predicting loan defaults using Gradient Boosting with undersampling, built with modern MLOps practices.

## Project Overview

This project implements an end-to-end machine learning solution for loan default prediction, featuring:

- **Best Model**: Gradient Boosting with undersampling (identified through comprehensive analysis)
- **MLOps Integration**: Complete CI/CD pipeline with GitHub Actions, GitLab CI, Jenkins, and Google Cloud Build
- **Production Ready**: Containerized deployment with monitoring and drift detection
- **Comprehensive Testing**: Unit tests and integration tests for all components

## Project Structure

```
Loan_Default_Prediction_Kiran/
├── data/                          # Data storage
├── modules/                       # Core ML modules
├── airflow/                       # Airflow orchestration
├── artifacts/                     # Model artifacts and outputs
├── tests/                         # Comprehensive test suite
├── .github/workflows/             # GitHub Actions CI/CD
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Container configuration
├── Jenkinsfile                    # Jenkins pipeline
├── .gitlab-ci.yml                 # GitLab CI configuration
└── cloudbuild.yaml               # Google Cloud Build
```

## Quick Start

### Prerequisites
- Python 3.9+
- Docker and Docker Compose
- Git

### Installation
```bash
git clone https://github.com/KiranMann/Loan_Default_Prediction.git
cd Loan_Default_Prediction
pip install -r requirements.txt
```

## CI/CD Integration

This project includes comprehensive CI/CD pipelines for multiple platforms:

### GitHub Actions
- Automated testing across multiple Python versions
- Security scanning and vulnerability detection
- Docker image building and validation
- Code quality checks with black, isort, flake8, and ruff

### GitLab CI
- Multi-stage pipeline with parallel testing
- Container security scanning
- Automated deployment to staging and production
- Monitoring and alerting setup

### Jenkins
- Declarative pipeline with parameterized builds
- Parallel execution of quality checks
- GCP integration for cloud deployments
- Slack notifications for pipeline status

### Google Cloud Build
- Native GCP integration
- Vertex AI training job triggers
- Model registry updates
- Kubernetes deployment automation

## Model Performance

The Gradient Boosting model with undersampling achieved:
- **ROC AUC**: 0.85+ (Excellent discriminative performance)
- **F1-Score**: 0.77+ (Balanced performance)
- **Precision**: 0.75+ (Low false positive rate)
- **Recall**: 0.80+ (Good default detection rate)

## Running the Project

### Local Development
```bash
# Run the main pipeline
python LoanDefaultPrediction_pipeline.py

# Start development environment
docker-compose -f docker-compose.dev.yml up -d
```

### CI/CD Pipeline Execution
The GitHub Actions workflow will automatically run when you push to the main branch, performing:
1. Code quality checks
2. Security scanning
3. Multi-version testing
4. Docker image validation
5. Configuration validation

## Testing
```bash
pytest tests/ -v --cov=modules --cov-report=html
```

## Author
**Kiran Mann**
- GitHub: KiranMann/Loan_Default_Prediction
