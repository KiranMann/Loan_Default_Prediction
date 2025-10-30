"""
Test module for feature engineering functionality.
"""

import pytest
import pandas as pd
import numpy as np
from modules.feature_engineering import FeatureEngineer


class TestFeatureEngineer:
    """Test cases for FeatureEngineer class."""
    
    def create_sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        data = {
            'Score_Source_2': np.random.uniform(0, 1, 100),
            'Score_Source_3': np.random.uniform(0, 1, 100),
            'Credit_Amount': np.random.uniform(0, 1, 100),
            'Employed_Days': np.random.uniform(0, 1, 100),
            'Loan_Annuity': np.random.uniform(0, 1, 100),
            'Phone_Change': np.random.uniform(0, 1, 100),
            'Age_Days': np.random.uniform(0, 1, 100),
            'Registration_Days': np.random.uniform(0, 1, 100),
            'ID_Days': np.random.uniform(0, 1, 100),
            'Population_Region_Relative': np.random.uniform(0, 1, 100),
            'Client_Income': np.random.uniform(0, 1, 100)
        }
        
        X = pd.DataFrame(data)
        y = pd.Series(np.random.choice([0, 1], 100))
        
        return X, y
    
    def test_initialization(self):
        """Test FeatureEngineer initialization."""
        fe = FeatureEngineer()
        
        assert fe.feature_selectors == {}
        assert fe.feature_transformers == {}
        assert fe.selected_features == []
        assert fe.is_fitted == False
    
    def test_create_domain_features(self):
        """Test domain feature creation."""
        X, y = self.create_sample_data()
        fe = FeatureEngineer()
        
        X_domain = fe.create_domain_features(X)
        
        # Check if new features are created
        assert X_domain.shape[1] >= X.shape[1]
        
        # Check specific domain features
        if 'Credit_Amount' in X.columns and 'Client_Income' in X.columns:
            assert 'Credit_Income_Ratio' in X_domain.columns
        
        if 'Age_Days' in X.columns:
            assert 'Age_Years' in X_domain.columns
    
    def test_create_statistical_features(self):
        """Test statistical feature creation."""
        X, y = self.create_sample_data()
        fe = FeatureEngineer()
        
        X_stats = fe.create_statistical_features(X)
        
        # Check if statistical features are created
        assert X_stats.shape[1] >= X.shape[1]
        
        # Check specific statistical features
        expected_stats_features = [
            'Feature_Mean', 'Feature_Std', 'Feature_Median',
            'Feature_Max', 'Feature_Min', 'Feature_Range'
        ]
        
        for feature in expected_stats_features:
            assert feature in X_stats.columns
    
    def test_remove_correlated_features(self):
        """Test removal of highly correlated features."""
        # Create data with high correlation
        np.random.seed(42)
        base_feature = np.random.uniform(0, 1, 100)
        
        data = {
            'feature1': base_feature,
            'feature2': base_feature + np.random.normal(0, 0.01, 100),  # Highly correlated
            'feature3': np.random.uniform(0, 1, 100),  # Independent
            'feature4': base_feature * 0.99 + np.random.normal(0, 0.001, 100)  # Highly correlated
        }
        
        X = pd.DataFrame(data)
        fe = FeatureEngineer()
        
        X_uncorr = fe.remove_correlated_features(X, threshold=0.95)
        
        # Should remove some highly correlated features
        assert X_uncorr.shape[1] < X.shape[1]
    
    def test_fit_transform(self):
        """Test fit_transform method."""
        X, y = self.create_sample_data()
        fe = FeatureEngineer()
        
        X_transformed = fe.fit_transform(X, y)
        
        # Check that feature engineer is fitted
        assert fe.is_fitted == True
        assert len(fe.selected_features) > 0
        
        # Check output shape
        assert X_transformed.shape[0] == X.shape[0]
        assert len(X_transformed.columns) == len(fe.selected_features)
    
    def test_transform_after_fit(self):
        """Test transform method after fitting."""
        X, y = self.create_sample_data()
        fe = FeatureEngineer()
        
        # Fit on training data
        X_train_transformed = fe.fit_transform(X, y)
        
        # Create new test data
        X_test, _ = self.create_sample_data()
        
        # Transform test data
        X_test_transformed = fe.transform(X_test)
        
        # Check that output has same number of features
        assert X_test_transformed.shape[1] == X_train_transformed.shape[1]
        assert list(X_test_transformed.columns) == list(X_train_transformed.columns)
    
    def test_transform_without_fit_raises_error(self):
        """Test that transform without fit raises error."""
        X, y = self.create_sample_data()
        fe = FeatureEngineer()
        
        with pytest.raises(ValueError, match="FeatureEngineer must be fitted"):
            fe.transform(X)
    
    def test_get_feature_importance(self):
        """Test feature importance extraction."""
        X, y = self.create_sample_data()
        fe = FeatureEngineer()
        
        # Fit the feature engineer
        fe.fit_transform(X, y)
        
        # Get feature importance
        importance = fe.get_feature_importance()
        
        # Check that we get importance scores
        assert isinstance(importance, dict)
        
        if importance:  # If RFE was used and has feature importances
            assert len(importance) <= len(fe.selected_features)
            assert all(isinstance(v, (int, float)) for v in importance.values())
    
    def test_get_feature_info(self):
        """Test feature info extraction."""
        X, y = self.create_sample_data()
        fe = FeatureEngineer()
        
        # Before fitting
        info_before = fe.get_feature_info()
        assert info_before['is_fitted'] == False
        assert info_before['num_features'] == 0
        
        # After fitting
        fe.fit_transform(X, y)
        info_after = fe.get_feature_info()
        
        assert info_after['is_fitted'] == True
        assert info_after['num_features'] > 0
        assert 'selected_features' in info_after
        assert 'feature_selectors' in info_after
    
    def test_categorical_feature_handling(self):
        """Test handling of categorical features."""
        X, y = self.create_sample_data()
        
        # Add categorical features
        X['category1'] = np.random.choice(['A', 'B', 'C'], 100)
        X['category2'] = np.random.choice(['X', 'Y'], 100)
        
        fe = FeatureEngineer()
        X_transformed = fe.fit_transform(X, y)
        
        # Should handle categorical features without errors
        assert X_transformed.shape[0] == X.shape[0]
        assert fe.is_fitted == True
    
    def test_feature_selection_with_small_dataset(self):
        """Test feature selection behavior with small dataset."""
        # Create small dataset
        np.random.seed(42)
        X = pd.DataFrame(np.random.uniform(0, 1, (20, 5)))
        y = pd.Series(np.random.choice([0, 1], 20))
        
        fe = FeatureEngineer()
        X_transformed = fe.fit_transform(X, y)
        
        # Should complete without errors
        assert X_transformed.shape[0] == X.shape[0]
        assert fe.is_fitted == True


if __name__ == '__main__':
    pytest.main([__file__])