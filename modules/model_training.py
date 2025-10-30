"""
Model training module for loan default prediction.

This module handles model training, hyperparameter tuning, and model selection
with focus on Gradient Boosting with undersampling as the best performing approach.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
import logging
import joblib
import os
import json
import time
from datetime import datetime
from .mlflow_tracking import get_global_tracker

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Comprehensive model training class with focus on Gradient Boosting.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the ModelTrainer.
        
        Args:
            config: Configuration dictionary for training parameters
        """
        self.config = config or {}
        self.models = {}
        self.best_model = None
        self.best_pipeline = None
        self.cv_results = {}
        self.training_history = []
        
    def get_models(self) -> Dict[str, Any]:
        """
        Get dictionary of models to train.
        
        Returns:
            Dictionary of model instances
        """
        models = {
            'gradient_boosting': GradientBoostingClassifier(random_state=42),
            'random_forest': RandomForestClassifier(random_state=42),
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'decision_tree': DecisionTreeClassifier(random_state=42),
            'naive_bayes': BernoulliNB()
        }
        return models
    
    def get_sampling_strategies(self) -> Dict[str, Any]:
        """
        Get dictionary of sampling strategies.
        
        Returns:
            Dictionary of sampling strategy instances
        """
        strategies = {
            'undersampling': RandomUnderSampler(random_state=42),
            'oversampling': SMOTE(random_state=42),
            'combine_smote_tomek': SMOTETomek(random_state=42),
            'tomek_links': TomekLinks(),
            'random_oversampling': RandomOverSampler(random_state=42)
        }
        return strategies
    
    def get_hyperparameter_grids(self) -> Dict[str, Dict]:
        """
        Get hyperparameter grids for different models.
        
        Returns:
            Dictionary of hyperparameter grids
        """
        param_grids = {
            'gradient_boosting': {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 0.9, 1.0],
                'max_features': ['sqrt', 'log2', None]
            },
            'random_forest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2']
            },
            'logistic_regression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'decision_tree': {
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'criterion': ['gini', 'entropy']
            }
        }
        return param_grids
    
    def train_baseline_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                            X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Dict]:
        """
        Train baseline models without sampling.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            Dictionary of model results
        """
        models = self.get_models()
        results = {}
        
        for name, model in models.items():
            logger.info(f"Training baseline {name}...")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_val)
                y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                results[name] = self._calculate_metrics(y_val, y_pred, y_pred_proba)
                results[name]['model'] = model
                
                logger.info(f"{name} - ROC AUC: {results[name]['roc_auc']:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                results[name] = {'error': str(e)}
        
        return results
    
    def train_with_sampling(self, X_train: pd.DataFrame, y_train: pd.Series, 
                          X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Dict]:
        """
        Train models with different sampling strategies.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            Dictionary of model results with sampling
        """
        models = self.get_models()
        samplers = self.get_sampling_strategies()
        results = {}
        
        for model_name, model in models.items():
            for sampler_name, sampler in samplers.items():
                pipeline_name = f"{model_name}_{sampler_name}"
                logger.info(f"Training {pipeline_name}...")
                
                try:
                    # Create pipeline with sampling and model
                    pipeline = ImbPipeline([
                        ('sampler', sampler),
                        ('classifier', model)
                    ])
                    
                    # Train pipeline
                    pipeline.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = pipeline.predict(X_val)
                    y_pred_proba = pipeline.predict_proba(X_val)[:, 1]
                    
                    # Calculate metrics
                    results[pipeline_name] = self._calculate_metrics(y_val, y_pred, y_pred_proba)
                    results[pipeline_name]['pipeline'] = pipeline
                    
                    logger.info(f"{pipeline_name} - ROC AUC: {results[pipeline_name]['roc_auc']:.4f}")
                    
                except Exception as e:
                    logger.error(f"Error training {pipeline_name}: {str(e)}")
                    results[pipeline_name] = {'error': str(e)}
        
        return results
    
    def tune_best_model(self, X_train: pd.DataFrame, y_train: pd.Series, 
                       best_model_name: str = 'gradient_boosting_undersampling') -> Dict[str, Any]:
        """
        Perform hyperparameter tuning on the best model (Gradient Boosting with undersampling).
        
        Args:
            X_train: Training features
            y_train: Training target
            best_model_name: Name of the best model to tune
            
        Returns:
            Dictionary containing tuning results
        """
        logger.info(f"Tuning hyperparameters for {best_model_name}...")
        
        # Create the pipeline
        pipeline = ImbPipeline([
            ('sampler', RandomUnderSampler(random_state=42)),
            ('classifier', GradientBoostingClassifier(random_state=42))
        ])
        
        # Define parameter grid with pipeline prefixes
        param_grid = {
            'classifier__n_estimators': [100, 200, 300, 500],
            'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'classifier__max_depth': [3, 5, 7, 9],
            'classifier__subsample': [0.8, 0.9, 1.0],
            'classifier__max_features': ['sqrt', 'log2', None],
            'sampler__sampling_strategy': [0.5, 0.7, 0.9, 'auto']
        }
        
        # Set up cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        # Perform grid search
        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Store results
        tuning_results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_,
            'best_estimator': grid_search.best_estimator_
        }
        
        self.best_pipeline = grid_search.best_estimator_
        
        logger.info(f"Best ROC AUC: {grid_search.best_score_:.4f}")
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        return tuning_results
    
    def cross_validate_model(self, pipeline: Any, X: pd.DataFrame, y: pd.Series, 
                           cv_folds: int = 5) -> Dict[str, Any]:
        """
        Perform cross-validation on a model pipeline.
        
        Args:
            pipeline: Model pipeline to validate
            X: Features
            y: Target
            cv_folds: Number of CV folds
            
        Returns:
            Dictionary of CV results
        """
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # Scoring metrics
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        cv_results = {}
        for metric in scoring:
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring=metric)
            cv_results[metric] = {
                'scores': scores.tolist(),
                'mean': scores.mean(),
                'std': scores.std()
            }
        
        logger.info(f"Cross-validation results:")
        for metric, results in cv_results.items():
            logger.info(f"{metric}: {results['mean']:.4f} (+/- {results['std'] * 2:.4f})")
        
        return cv_results
    
    def train_final_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """
        Train the final model with best parameters.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Trained final model pipeline
        """
        if self.best_pipeline is None:
            logger.warning("No best pipeline found. Training default Gradient Boosting with undersampling.")
            
            # Create default best pipeline
            self.best_pipeline = ImbPipeline([
                ('sampler', RandomUnderSampler(random_state=42, sampling_strategy=0.7)),
                ('classifier', GradientBoostingClassifier(
                    n_estimators=300,
                    learning_rate=0.1,
                    max_depth=5,
                    subsample=0.9,
                    max_features='sqrt',
                    random_state=42
                ))
            ])
        
        # Train the final model on all training data
        logger.info("Training final model...")
        self.best_pipeline.fit(X_train, y_train)
        
        # Store training metadata
        training_metadata = {
            'timestamp': datetime.now().isoformat(),
            'training_samples': len(X_train),
            'positive_samples': int(y_train.sum()),
            'negative_samples': int(len(y_train) - y_train.sum()),
            'features': X_train.columns.tolist(),
            'model_type': 'gradient_boosting_undersampling'
        }
        
        self.training_history.append(training_metadata)
        
        return self.best_pipeline
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                          y_pred_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Calculate comprehensive metrics for model evaluation.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)
            
        Returns:
            Dictionary of metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0)
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        return metrics
    
    def train_with_mlflow_tracking(self, X_train: pd.DataFrame, y_train: pd.Series,
                                  X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                                  run_name: str = None) -> Dict[str, Any]:
        """
        Train models with comprehensive MLflow experiment tracking.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            run_name: Name for the MLflow run
            
        Returns:
            Dictionary containing training results and MLflow run info
        """
        
        # Initialize MLflow tracker
        tracker = get_global_tracker()
        
        if run_name is None:
            run_name = f"loan_default_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Start MLflow run
        run_id = tracker.start_run(
            run_name=run_name,
            tags={
                "pipeline_stage": "model_training",
                "model_type": "gradient_boosting",
                "sampling_strategy": "undersampling",
                "project": "loan_default_prediction"
            }
        )
        
        try:
            start_time = time.time()
            logger.info(f"Starting model training with MLflow tracking - Run ID: {run_id}")
            
            # Split validation set if not provided
            if X_val is None or y_val is None:
                X_train_split, X_val, y_train_split, y_val = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
                )
                X_train = X_train_split
                y_train = y_train_split
            
            # Log dataset information
            tracker.log_data_processing_metrics(
                original_shape=(len(X_train) + len(X_val), X_train.shape[1]),
                processed_shape=(len(X_train), X_train.shape[1]),
                processing_time=0,  # No processing in this step
            )
            
            # Train the best model (Gradient Boosting with undersampling)
            logger.info("Training Gradient Boosting with undersampling...")
            
            # Create undersampler
            undersampler = RandomUnderSampler(random_state=42)
            X_train_resampled, y_train_resampled = undersampler.fit_resample(X_train, y_train)
            
            # Train model
            model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                subsample=0.8,
                max_features='sqrt'
            )
            
            model.fit(X_train_resampled, y_train_resampled)
            
            # Make predictions
            y_train_pred = model.predict(X_train_resampled)
            y_train_pred_proba = model.predict_proba(X_train_resampled)[:, 1]
            
            y_val_pred = model.predict(X_val)
            y_val_pred_proba = model.predict_proba(X_val)[:, 1]
            
            # Calculate metrics
            train_metrics = self._calculate_metrics(y_train_resampled, y_train_pred, y_train_pred_proba)
            val_metrics = self._calculate_metrics(y_val, y_val_pred, y_val_pred_proba)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_resampled, y_train_resampled, cv=5, scoring='f1_weighted')
            
            training_time = time.time() - start_time
            
            # Log to MLflow
            hyperparameters = {
                'n_estimators': model.n_estimators,
                'learning_rate': model.learning_rate,
                'max_depth': model.max_depth,
                'subsample': model.subsample,
                'max_features': model.max_features,
                'random_state': model.random_state,
                'sampling_strategy': 'undersampling',
                'undersampler_random_state': 42
            }
            
            tracker.log_model_training_metrics(
                model=model,
                train_metrics=train_metrics,
                validation_metrics=val_metrics,
                hyperparameters=hyperparameters,
                training_time=training_time,
                cv_scores=cv_scores
            )
            
            # Store results
            self.best_pipeline = model
            self.training_history.append({
                'timestamp': datetime.now().isoformat(),
                'model_type': 'GradientBoostingClassifier',
                'sampling_strategy': 'undersampling',
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'hyperparameters': hyperparameters,
                'training_time': training_time,
                'cv_scores': cv_scores.tolist(),
                'mlflow_run_id': run_id
            })
            
            # Register model in MLflow
            model_version = tracker.register_model(
                model_name="loan_default_gradient_boosting",
                stage="Staging",
                description=f"Gradient Boosting model with undersampling. Validation F1: {val_metrics['f1_score']:.4f}"
            )
            
            logger.info(f"Training completed successfully in {training_time:.2f} seconds")
            logger.info(f"Validation F1 Score: {val_metrics['f1_score']:.4f}")
            logger.info(f"Model registered as version {model_version}")
            
            # End MLflow run
            tracker.end_run(status="FINISHED")
            
            return {
                'model': model,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'cv_scores': cv_scores,
                'training_time': training_time,
                'mlflow_run_id': run_id,
                'model_version': model_version,
                'hyperparameters': hyperparameters
            }
            
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            tracker.end_run(status="FAILED")
            raise e
        """
        Save the trained model and metadata.
        
        Args:
            save_dir: Directory to save the model
            model_version: Version string for the model
            
        Returns:
            Path to saved model file
        """
        os.makedirs(save_dir, exist_ok=True)
        
        if model_version is None:
            model_version = f"v{len(self.training_history)}"
        
        # Save model
        model_path = os.path.join(save_dir, f"model_{model_version}.pkl")
        joblib.dump(self.best_pipeline, model_path)
        
        # Save metadata
        metadata = {
            'model_version': model_version,
            'timestamp': datetime.now().isoformat(),
            'training_history': self.training_history,
            'config': self.config
        }
        
        metadata_path = os.path.join(save_dir, f"model_metadata_{model_version}.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Metadata saved to {metadata_path}")
        
        return model_path
    
    def load_model(self, model_path: str) -> Any:
        """
        Load a trained model.
        
        Args:
            model_path: Path to the saved model
            
        Returns:
            Loaded model pipeline
        """
        self.best_pipeline = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        return self.best_pipeline
    
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions using the trained model.
        
        Args:
            X: Features for prediction
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if self.best_pipeline is None:
            raise ValueError("No trained model available. Train or load a model first.")
        
        predictions = self.best_pipeline.predict(X)
        probabilities = self.best_pipeline.predict_proba(X)[:, 1]
        
        return predictions, probabilities
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the trained model.
        
        Returns:
            Dictionary containing model information
        """
        if self.best_pipeline is None:
            return {'status': 'No model trained'}
        
        info = {
            'model_type': type(self.best_pipeline.named_steps['classifier']).__name__,
            'sampler_type': type(self.best_pipeline.named_steps['sampler']).__name__,
            'training_history': self.training_history,
            'config': self.config
        }
        
        # Get feature importance if available
        classifier = self.best_pipeline.named_steps['classifier']
        if hasattr(classifier, 'feature_importances_'):
            info['feature_importances'] = classifier.feature_importances_.tolist()
        
        return info