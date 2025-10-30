"""
Kubeflow pipeline definition for loan default prediction ML workflow.

This module defines the complete ML pipeline using Kubeflow Pipelines DSL,
including data processing, feature engineering, model training, and evaluation.
"""

import kfp
from kfp import dsl
from kfp.components import InputPath, OutputPath, create_component_from_func
from typing import Dict, Any
import json


@create_component_from_func
def load_and_validate_data_op(
    data_path: InputPath('CSV'),
    processed_data_path: OutputPath('CSV'),
    validation_report_path: OutputPath('JSON')
) -> None:
    """
    Load and validate input data.
    
    Args:
        data_path: Path to input CSV data
        processed_data_path: Path to save processed data
        validation_report_path: Path to save validation report
    """
    import pandas as pd
    import json
    from modules.schema_validation import validate_dataframe
    from modules.data_processing import DataProcessor
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Validate data schema
    validation_results = validate_dataframe(df)
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Basic data processing
    df_clean = processor.clean_data(df)
    
    # Save processed data
    df_clean.to_csv(processed_data_path, index=False)
    
    # Save validation report
    with open(validation_report_path, 'w') as f:
        json.dump(validation_results, f, indent=2)


@create_component_from_func
def feature_engineering_op(
    data_path: InputPath('CSV'),
    engineered_features_path: OutputPath('CSV'),
    feature_info_path: OutputPath('JSON')
) -> None:
    """
    Perform feature engineering.
    
    Args:
        data_path: Path to input data
        engineered_features_path: Path to save engineered features
        feature_info_path: Path to save feature information
    """
    import pandas as pd
    import json
    from modules.feature_engineering import FeatureEngineer
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Separate features and target
    if 'Default' in df.columns:
        X = df.drop('Default', axis=1)
        y = df['Default']
    else:
        X = df
        y = None
    
    # Initialize feature engineer
    feature_engineer = FeatureEngineer()
    
    # Apply feature engineering
    if y is not None:
        X_engineered = feature_engineer.fit_transform(X, y)
        # Combine with target
        df_engineered = X_engineered.copy()
        df_engineered['Default'] = y
    else:
        X_engineered = feature_engineer.transform(X)
        df_engineered = X_engineered
    
    # Save engineered features
    df_engineered.to_csv(engineered_features_path, index=False)
    
    # Save feature information
    feature_info = feature_engineer.get_feature_info()
    with open(feature_info_path, 'w') as f:
        json.dump(feature_info, f, indent=2)


@create_component_from_func
def train_model_op(
    data_path: InputPath('CSV'),
    model_path: OutputPath('PKL'),
    training_metrics_path: OutputPath('JSON')
) -> None:
    """
    Train the loan default prediction model.
    
    Args:
        data_path: Path to training data
        model_path: Path to save trained model
        training_metrics_path: Path to save training metrics
    """
    import pandas as pd
    import json
    import joblib
    from sklearn.model_selection import train_test_split
    from modules.model_training import ModelTrainer
    
    # Load data
    df = pd.read_csv(data_path)
    X = df.drop('Default', axis=1)
    y = df['Default']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Train model with sampling
    sampling_results = trainer.train_with_sampling(X_train, y_train, X_test, y_test)
    
    # Tune best model (Gradient Boosting with undersampling)
    tuning_results = trainer.tune_best_model(X_train, y_train)
    
    # Train final model
    final_model = trainer.train_final_model(X_train, y_train)
    
    # Save model
    joblib.dump(final_model, model_path)
    
    # Save training metrics
    metrics = {
        'sampling_results': {k: v for k, v in sampling_results.items() if 'pipeline' not in k and 'model' not in k},
        'tuning_results': {
            'best_params': tuning_results['best_params'],
            'best_score': tuning_results['best_score']
        },
        'model_info': trainer.get_model_info()
    }
    
    with open(training_metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)


@create_component_from_func
def evaluate_model_op(
    model_path: InputPath('PKL'),
    test_data_path: InputPath('CSV'),
    evaluation_report_path: OutputPath('JSON'),
    plots_path: OutputPath('Tarball')
) -> None:
    """
    Evaluate the trained model.
    
    Args:
        model_path: Path to trained model
        test_data_path: Path to test data
        evaluation_report_path: Path to save evaluation report
        plots_path: Path to save evaluation plots
    """
    import pandas as pd
    import json
    import joblib
    import os
    import tarfile
    from modules.evaluation import ModelEvaluator
    
    # Load model
    model = joblib.load(model_path)
    
    # Load test data
    df = pd.read_csv(test_data_path)
    X_test = df.drop('Default', axis=1)
    y_test = df['Default']
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate model
    metrics = evaluator.evaluate_model(y_test, y_pred, y_pred_proba, "gradient_boosting_model")
    
    # Generate evaluation report
    plots_dir = "/tmp/evaluation_plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    report = evaluator.generate_evaluation_report("gradient_boosting_model", plots_dir)
    
    # Save evaluation report
    with open(evaluation_report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Create tarball of plots
    with tarfile.open(plots_path, "w:gz") as tar:
        tar.add(plots_dir, arcname="plots")


@create_component_from_func
def monitor_model_op(
    model_path: InputPath('PKL'),
    reference_data_path: InputPath('CSV'),
    new_data_path: InputPath('CSV'),
    monitoring_report_path: OutputPath('JSON')
) -> None:
    """
    Monitor model for drift and performance.
    
    Args:
        model_path: Path to model
        reference_data_path: Path to reference data
        new_data_path: Path to new data for monitoring
        monitoring_report_path: Path to save monitoring report
    """
    import pandas as pd
    import json
    import joblib
    from modules.monitoring import ModelMonitor
    
    # Load data
    df_reference = pd.read_csv(reference_data_path)
    df_new = pd.read_csv(new_data_path)
    
    # Load model
    model = joblib.load(model_path)
    
    # Initialize monitor
    monitor = ModelMonitor()
    
    # Set reference data
    X_ref = df_reference.drop('Default', axis=1) if 'Default' in df_reference.columns else df_reference
    y_ref = df_reference['Default'] if 'Default' in df_reference.columns else None
    monitor.set_reference_data(X_ref, y_ref)
    
    # Detect data drift
    X_new = df_new.drop('Default', axis=1) if 'Default' in df_new.columns else df_new
    drift_results = monitor.detect_data_drift(X_new)
    
    # Monitor performance if labels available
    performance_results = None
    if 'Default' in df_new.columns:
        y_new = df_new['Default']
        y_pred = model.predict(X_new)
        y_pred_proba = model.predict_proba(X_new)[:, 1]
        performance_results = monitor.monitor_model_performance(y_new, y_pred, y_pred_proba)
    
    # Generate monitoring report
    monitoring_report = monitor.generate_monitoring_report()
    
    # Combine results
    full_report = {
        'drift_results': drift_results,
        'performance_results': performance_results,
        'monitoring_report': monitoring_report
    }
    
    # Save monitoring report
    with open(monitoring_report_path, 'w') as f:
        json.dump(full_report, f, indent=2)


@dsl.pipeline(
    name='loan-default-prediction-pipeline',
    description='Complete ML pipeline for loan default prediction'
)
def loan_default_prediction_pipeline(
    data_path: str = '/data/processed_data.csv',
    model_version: str = 'v1'
):
    """
    Complete Kubeflow pipeline for loan default prediction.
    
    Args:
        data_path: Path to input data
        model_version: Version of the model to train
    """
    
    # Step 1: Load and validate data
    load_data_task = load_and_validate_data_op(data_path)
    
    # Step 2: Feature engineering
    feature_engineering_task = feature_engineering_op(
        load_data_task.outputs['processed_data_path']
    )
    
    # Step 3: Train model
    train_model_task = train_model_op(
        feature_engineering_task.outputs['engineered_features_path']
    )
    
    # Step 4: Evaluate model
    evaluate_model_task = evaluate_model_op(
        train_model_task.outputs['model_path'],
        feature_engineering_task.outputs['engineered_features_path']
    )
    
    # Step 5: Monitor model (using same data for demo - in production use new data)
    monitor_model_task = monitor_model_op(
        train_model_task.outputs['model_path'],
        feature_engineering_task.outputs['engineered_features_path'],
        feature_engineering_task.outputs['engineered_features_path']
    )
    
    # Set resource requirements
    load_data_task.container.set_memory_request('1Gi')
    load_data_task.container.set_cpu_request('500m')
    
    feature_engineering_task.container.set_memory_request('2Gi')
    feature_engineering_task.container.set_cpu_request('1000m')
    
    train_model_task.container.set_memory_request('4Gi')
    train_model_task.container.set_cpu_request('2000m')
    
    evaluate_model_task.container.set_memory_request('2Gi')
    evaluate_model_task.container.set_cpu_request('1000m')
    
    monitor_model_task.container.set_memory_request('1Gi')
    monitor_model_task.container.set_cpu_request('500m')


def compile_pipeline(output_path: str = 'loan_default_pipeline.yaml'):
    """
    Compile the Kubeflow pipeline.
    
    Args:
        output_path: Path to save compiled pipeline
    """
    kfp.compiler.Compiler().compile(
        pipeline_func=loan_default_prediction_pipeline,
        package_path=output_path
    )
    print(f"Pipeline compiled and saved to {output_path}")


def run_pipeline(
    client: kfp.Client,
    experiment_name: str = 'loan-default-prediction',
    run_name: str = None,
    data_path: str = '/data/processed_data.csv',
    model_version: str = 'v1'
):
    """
    Run the Kubeflow pipeline.
    
    Args:
        client: Kubeflow Pipelines client
        experiment_name: Name of the experiment
        run_name: Name of the pipeline run
        data_path: Path to input data
        model_version: Version of the model
    """
    if run_name is None:
        from datetime import datetime
        run_name = f'loan-default-run-{datetime.now().strftime("%Y%m%d-%H%M%S")}'
    
    # Create or get experiment
    try:
        experiment = client.create_experiment(experiment_name)
    except:
        experiment = client.get_experiment(experiment_name=experiment_name)
    
    # Submit pipeline run
    run_result = client.run_pipeline(
        experiment_id=experiment.id,
        job_name=run_name,
        pipeline_func=loan_default_prediction_pipeline,
        params={
            'data_path': data_path,
            'model_version': model_version
        }
    )
    
    print(f"Pipeline run submitted: {run_result.id}")
    return run_result


if __name__ == '__main__':
    # Compile pipeline
    compile_pipeline()
    
    # Example of running pipeline (requires Kubeflow setup)
    # client = kfp.Client(host='<KUBEFLOW_HOST>')
    # run_pipeline(client)