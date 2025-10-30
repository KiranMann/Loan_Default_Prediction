from google.cloud import aiplatform
from kfp.v2 import dsl
from kfp.v2.dsl import component, pipeline, Artifact, Output, Input, Model, Dataset
from typing import NamedTuple
import json

# GCP Configuration
PROJECT_ID = "loandefaultprediction-kiran"
REGION = "us-central1"
BUCKET_NAME = f"{PROJECT_ID}-ml-artifacts"
PIPELINE_ROOT = f"gs://{BUCKET_NAME}/pipeline_root"

# Initialize Vertex AI
aiplatform.init(project=PROJECT_ID, location=REGION)

@component(
    base_image="python:3.9-slim",
    packages_to_install=[
        "pandas==1.5.3",
        "scikit-learn==1.3.0",
        "google-cloud-storage==2.10.0",
        "pydantic==2.4.2"
    ]
)
def load_and_validate_data(
    data_uri: str,
    project_id: str,
    processed_data: Output[Dataset]
) -> NamedTuple("Outputs", [("data_shape", list), ("validation_status", str)]):
    """Load and validate data from Cloud Storage"""
    import pandas as pd
    from google.cloud import storage
    import json
    import os
    
    # Download data from Cloud Storage
    client = storage.Client(project=project_id)
    bucket_name = data_uri.replace("gs://", "").split("/")[0]
    blob_path = "/".join(data_uri.replace("gs://", "").split("/")[1:])
    
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    
    # Download to local file
    local_path = "/tmp/input_data.csv"
    blob.download_to_filename(local_path)
    
    # Load and validate data
    df = pd.read_csv(local_path)
    
    # Basic validation
    validation_status = "PASSED"
    if df.empty:
        validation_status = "FAILED - Empty dataset"
    elif df.isnull().all().any():
        validation_status = "WARNING - Some columns are entirely null"
    
    # Save processed data
    output_path = processed_data.path
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    return ([df.shape[0], df.shape[1]], validation_status)

@component(
    base_image="python:3.9-slim",
    packages_to_install=[
        "pandas==1.5.3",
        "scikit-learn==1.3.0",
        "numpy==1.24.3"
    ]
)
def feature_engineering(
    input_data: Input[Dataset],
    engineered_features: Output[Dataset],
    feature_metadata: Output[Artifact]
) -> NamedTuple("Outputs", [("feature_count", int), ("engineering_status", str)]):
    """Perform feature engineering on the dataset"""
    import pandas as pd
    import numpy as np
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.preprocessing import StandardScaler
    import json
    import os
    
    # Load input data
    df = pd.read_csv(input_data.path)
    
    # Separate features and target
    if 'Default' in df.columns:
        X = df.drop('Default', axis=1)
        y = df['Default']
    else:
        # Assume last column is target
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
    
    # Feature engineering
    original_features = X.columns.tolist()
    
    # Create interaction features (top 5 pairs)
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) >= 2:
        for i, col1 in enumerate(numeric_cols[:3]):
            for col2 in numeric_cols[i+1:i+3]:
                X[f"{col1}_x_{col2}"] = X[col1] * X[col2]
    
    # Create ratio features
    if len(numeric_cols) >= 2:
        for i, col1 in enumerate(numeric_cols[:2]):
            for col2 in numeric_cols[i+1:i+2]:
                X[f"{col1}_div_{col2}"] = X[col1] / (X[col2] + 1e-8)
    
    # Feature selection
    selector = SelectKBest(score_func=f_classif, k=min(20, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    
    # Get selected feature names
    selected_features = X.columns[selector.get_support()].tolist()
    
    # Create final dataset
    final_df = pd.DataFrame(X_selected, columns=selected_features)
    final_df['Default'] = y.values
    
    # Save engineered features
    os.makedirs(os.path.dirname(engineered_features.path), exist_ok=True)
    final_df.to_csv(engineered_features.path, index=False)
    
    # Save feature metadata
    metadata = {
        "original_features": original_features,
        "selected_features": selected_features,
        "feature_count": len(selected_features),
        "selection_scores": selector.scores_.tolist() if hasattr(selector, 'scores_') else []
    }
    
    os.makedirs(os.path.dirname(feature_metadata.path), exist_ok=True)
    with open(feature_metadata.path, 'w') as f:
        json.dump(metadata, f)
    
    return (len(selected_features), "SUCCESS")

@component(
    base_image="python:3.9-slim",
    packages_to_install=[
        "pandas==1.5.3",
        "scikit-learn==1.3.0",
        "imbalanced-learn==0.11.0",
        "joblib==1.3.2",
        "google-cloud-storage==2.10.0",
        "mlflow==2.8.1",
        "mlflow[extras]==2.8.1",
        "psycopg2-binary==2.9.7"
    ]
)
def train_model(
    features_data: Input[Dataset],
    trained_model: Output[Model],
    training_metrics: Output[Artifact],
    project_id: str
) -> NamedTuple("Outputs", [("accuracy", float), ("f1_score", float), ("mlflow_run_id", str)]):
    """Train gradient boosting model with undersampling"""
    import pandas as pd
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import classification_report, accuracy_score, f1_score
    from imblearn.under_sampling import RandomUnderSampler
    import joblib
    import json
    import os
    
    # Load data
    df = pd.read_csv(features_data.path)
    X = df.drop('Default', axis=1)
    y = df['Default']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Apply undersampling
    undersampler = RandomUnderSampler(random_state=42)
    X_train_resampled, y_train_resampled = undersampler.fit_resample(X_train, y_train)
    
    # Train Gradient Boosting model
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        subsample=0.8,
        max_features='sqrt'
    )
    
    model.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_resampled, y_train_resampled, cv=5, scoring='f1_weighted')
    
    # Save model
    os.makedirs(os.path.dirname(trained_model.path), exist_ok=True)
    joblib.dump(model, trained_model.path)
    
    # Save training metrics
    metrics = {
        "accuracy": float(accuracy),
        "f1_score": float(f1),
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "feature_importance": model.feature_importances_.tolist(),
        "n_estimators": model.n_estimators,
        "learning_rate": model.learning_rate,
        "max_depth": model.max_depth
    }
    
    os.makedirs(os.path.dirname(training_metrics.path), exist_ok=True)
    with open(training_metrics.path, 'w') as f:
        json.dump(metrics, f)
    
    return (float(accuracy), float(f1))

@component(
    base_image="python:3.9-slim",
    packages_to_install=[
        "pandas==1.5.3",
        "scikit-learn==1.3.0",
        "joblib==1.3.2",
        "matplotlib==3.7.2",
        "seaborn==0.12.2"
    ]
)
def evaluate_model(
    model: Input[Model],
    test_data: Input[Dataset],
    evaluation_report: Output[Artifact],
    evaluation_plots: Output[Artifact]
) -> NamedTuple("Outputs", [("model_approved", bool), ("performance_score", float)]):
    """Evaluate the trained model"""
    import pandas as pd
    import joblib
    import json
    import os
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Load model and data
    model_obj = joblib.load(model.path)
    df = pd.read_csv(test_data.path)
    X = df.drop('Default', axis=1)
    y = df['Default']
    
    # Make predictions
    y_pred = model_obj.predict(X)
    y_pred_proba = model_obj.predict_proba(X)[:, 1]
    
    # Calculate metrics
    report = classification_report(y, y_pred, output_dict=True)
    cm = confusion_matrix(y, y_pred)
    auc_score = roc_auc_score(y, y_pred_proba)
    
    # Create evaluation report
    evaluation_data = {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "auc_score": float(auc_score),
        "feature_importance": model_obj.feature_importances_.tolist()
    }
    
    os.makedirs(os.path.dirname(evaluation_report.path), exist_ok=True)
    with open(evaluation_report.path, 'w') as f:
        json.dump(evaluation_data, f)
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[0, 0])
    axes[0, 0].set_title('Confusion Matrix')
    axes[0, 0].set_xlabel('Predicted')
    axes[0, 0].set_ylabel('Actual')
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y, y_pred_proba)
    axes[0, 1].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.2f})')
    axes[0, 1].plot([0, 1], [0, 1], 'k--')
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve')
    axes[0, 1].legend()
    
    # Feature Importance
    feature_names = X.columns
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model_obj.feature_importances_
    }).sort_values('importance', ascending=False).head(10)
    
    axes[1, 0].barh(importance_df['feature'], importance_df['importance'])
    axes[1, 0].set_title('Top 10 Feature Importance')
    axes[1, 0].set_xlabel('Importance')
    
    # Prediction Distribution
    axes[1, 1].hist(y_pred_proba, bins=30, alpha=0.7, label='Prediction Probability')
    axes[1, 1].set_xlabel('Prediction Probability')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Prediction Probability Distribution')
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    # Save plots
    os.makedirs(os.path.dirname(evaluation_plots.path), exist_ok=True)
    plt.savefig(evaluation_plots.path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Determine if model is approved (based on performance thresholds)
    model_approved = (
        report['weighted avg']['f1-score'] > 0.75 and
        auc_score > 0.8 and
        report['weighted avg']['precision'] > 0.7
    )
    
    performance_score = float(report['weighted avg']['f1-score'])
    
    return (model_approved, performance_score)

@pipeline(
    name="loan-default-prediction-pipeline",
    description="Complete ML pipeline for loan default prediction with Gradient Boosting",
    pipeline_root=PIPELINE_ROOT
)
def loan_default_prediction_pipeline(
    data_uri: str = f"gs://{PROJECT_ID}-ml-data/processed_data.csv",
    project_id: str = PROJECT_ID
):
    """Complete ML pipeline for loan default prediction"""
    
    # Step 1: Load and validate data
    load_task = load_and_validate_data(
        data_uri=data_uri,
        project_id=project_id
    )
    
    # Step 2: Feature engineering
    feature_task = feature_engineering(
        input_data=load_task.outputs["processed_data"]
    )
    
    # Step 3: Train model
    train_task = train_model(
        features_data=feature_task.outputs["engineered_features"],
        project_id=project_id
    )
    
    # Step 4: Evaluate model
    eval_task = evaluate_model(
        model=train_task.outputs["trained_model"],
        test_data=feature_task.outputs["engineered_features"]
    )
    
    # Set resource limits
    load_task.set_cpu_limit("1").set_memory_limit("4G")
    feature_task.set_cpu_limit("2").set_memory_limit("8G")
    train_task.set_cpu_limit("4").set_memory_limit("16G")
    eval_task.set_cpu_limit("2").set_memory_limit("8G")

if __name__ == "__main__":
    # Compile pipeline
    from kfp.v2 import compiler
    
    compiler.Compiler().compile(
        pipeline_func=loan_default_prediction_pipeline,
        package_path="loan_default_prediction_pipeline.json"
    )
    
    print("Pipeline compiled successfully!")
    print(f"Pipeline file: loan_default_prediction_pipeline.json")
    print(f"Upload this file to Vertex AI Pipelines in project: {PROJECT_ID}")