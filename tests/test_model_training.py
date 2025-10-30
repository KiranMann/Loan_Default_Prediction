"""
Test module for model training functionality.
"""

import pytest
import pandas as pd
import numpy as np
from modules.model_training import ModelTrainer
from sklearn.model_selection import train_test_split


class TestModelTrainer:
    """Test cases for ModelTrainer class."""
    
    def create_sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        n_samples = 1000
        
        # Create features
        data = {
            'feature1': np.random.uniform(0, 1, n_samples),
            'feature2': np.random.uniform(0, 1, n_samples),
            'feature3': np.random.uniform(0, 1, n_samples),
            'feature4': np.random.uniform(0, 1, n_samples),
            'feature5': np.random.uniform(0, 1, n_samples)
        }
        
        X = pd.DataFrame(data)
        
        # Create target with some signal
        y = ((X['feature1'] + X['feature2'] + np.random.normal(0, 0.1, n_samples)) > 1).astype(int)
        
        return X, pd.Series(y)
    
    def test_initialization(self):
        """Test ModelTrainer initialization."""
        trainer = ModelTrainer()
        
        assert trainer.models == {}
        assert trainer.best_model is None
        assert trainer.best_pipeline is None
        assert trainer.cv_results == {}
        assert trainer.training_history == []
    
    def test_get_models(self):
        """Test get_models method."""
        trainer = ModelTrainer()
        models = trainer.get_models()
        
        assert isinstance(models, dict)
        assert 'gradient_boosting' in models
        assert 'random_forest' in models
        assert 'logistic_regression' in models
        assert len(models) > 0
    
    def test_get_sampling_strategies(self):
        """Test get_sampling_strategies method."""
        trainer = ModelTrainer()
        strategies = trainer.get_sampling_strategies()
        
        assert isinstance(strategies, dict)
        assert 'undersampling' in strategies
        assert 'oversampling' in strategies
        assert len(strategies) > 0
    
    def test_get_hyperparameter_grids(self):
        """Test get_hyperparameter_grids method."""
        trainer = ModelTrainer()
        grids = trainer.get_hyperparameter_grids()
        
        assert isinstance(grids, dict)
        assert 'gradient_boosting' in grids
        assert 'random_forest' in grids
        
        # Check structure of gradient boosting grid
        gb_grid = grids['gradient_boosting']
        assert 'n_estimators' in gb_grid
        assert 'learning_rate' in gb_grid
        assert 'max_depth' in gb_grid
    
    def test_train_baseline_models(self):
        """Test training baseline models."""
        X, y = self.create_sample_data()
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        trainer = ModelTrainer()
        results = trainer.train_baseline_models(X_train, y_train, X_val, y_val)
        
        assert isinstance(results, dict)
        assert len(results) > 0
        
        # Check that we have results for expected models
        expected_models = ['gradient_boosting', 'random_forest', 'logistic_regression']
        for model in expected_models:
            if model in results and 'error' not in results[model]:
                assert 'roc_auc' in results[model]
                assert 'accuracy' in results[model]
                assert 'model' in results[model]
    
    def test_train_with_sampling(self):
        """Test training with sampling strategies."""
        X, y = self.create_sample_data()
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        trainer = ModelTrainer()
        results = trainer.train_with_sampling(X_train, y_train, X_val, y_val)
        
        assert isinstance(results, dict)
        assert len(results) > 0
        
        # Check for expected model-sampler combinations
        expected_combinations = ['gradient_boosting_undersampling', 'random_forest_oversampling']
        
        for combo in results:
            if 'error' not in results[combo]:
                assert 'roc_auc' in results[combo]
                assert 'pipeline' in results[combo]
    
    def test_calculate_metrics(self):
        """Test _calculate_metrics method."""
        # Create simple test data
        y_true = pd.Series([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        y_pred_proba = np.array([0.1, 0.6, 0.8, 0.9, 0.2, 0.4])
        
        trainer = ModelTrainer()
        metrics = trainer._calculate_metrics(y_true, y_pred, y_pred_proba)
        
        assert isinstance(metrics, dict)
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'roc_auc' in metrics
        
        # Check that metrics are in valid ranges
        for metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
            assert 0 <= metrics[metric] <= 1
    
    def test_train_final_model(self):
        """Test training final model."""
        X, y = self.create_sample_data()
        
        trainer = ModelTrainer()
        final_model = trainer.train_final_model(X, y)
        
        assert final_model is not None
        assert trainer.best_pipeline is not None
        assert len(trainer.training_history) > 0
        
        # Check training metadata
        metadata = trainer.training_history[-1]
        assert 'timestamp' in metadata
        assert 'training_samples' in metadata
        assert 'features' in metadata
    
    def test_predict_without_model_raises_error(self):
        """Test that predict without trained model raises error."""
        X, y = self.create_sample_data()
        
        trainer = ModelTrainer()
        
        with pytest.raises(ValueError, match="No trained model available"):
            trainer.predict(X)
    
    def test_predict_with_trained_model(self):
        """Test prediction with trained model."""
        X, y = self.create_sample_data()
        
        trainer = ModelTrainer()
        trainer.train_final_model(X, y)
        
        predictions, probabilities = trainer.predict(X)
        
        assert len(predictions) == len(X)
        assert len(probabilities) == len(X)
        assert all(pred in [0, 1] for pred in predictions)
        assert all(0 <= prob <= 1 for prob in probabilities)
    
    def test_get_model_info(self):
        """Test get_model_info method."""
        trainer = ModelTrainer()
        
        # Before training
        info_before = trainer.get_model_info()
        assert info_before['status'] == 'No model trained'
        
        # After training
        X, y = self.create_sample_data()
        trainer.train_final_model(X, y)
        
        info_after = trainer.get_model_info()
        assert 'model_type' in info_after
        assert 'sampler_type' in info_after
        assert 'training_history' in info_after
    
    def test_cross_validate_model(self):
        """Test cross-validation functionality."""
        X, y = self.create_sample_data()
        
        trainer = ModelTrainer()
        trainer.train_final_model(X, y)
        
        cv_results = trainer.cross_validate_model(trainer.best_pipeline, X, y, cv_folds=3)
        
        assert isinstance(cv_results, dict)
        expected_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        for metric in expected_metrics:
            assert metric in cv_results
            assert 'mean' in cv_results[metric]
            assert 'std' in cv_results[metric]
            assert 'scores' in cv_results[metric]
    
    def test_model_with_imbalanced_data(self):
        """Test model training with imbalanced data."""
        X, y = self.create_sample_data()
        
        # Make data imbalanced (90% class 0, 10% class 1)
        n_minority = int(0.1 * len(y))
        y_imbalanced = pd.Series([0] * (len(y) - n_minority) + [1] * n_minority)
        
        trainer = ModelTrainer()
        final_model = trainer.train_final_model(X, y_imbalanced)
        
        assert final_model is not None
        
        # Make predictions
        predictions, probabilities = trainer.predict(X)
        
        # Should handle imbalanced data without errors
        assert len(predictions) == len(X)
        assert len(probabilities) == len(X)


if __name__ == '__main__':
    pytest.main([__file__])