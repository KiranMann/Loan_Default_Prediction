"""
Feature engineering module for loan default prediction.

This module handles advanced feature creation, selection, and engineering
for improving model performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures
import logging
import joblib
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Advanced feature engineering class for loan default prediction.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the FeatureEngineer.
        
        Args:
            config: Configuration dictionary for feature engineering parameters
        """
        self.config = config or {}
        self.feature_selectors = {}
        self.feature_transformers = {}
        self.selected_features = []
        self.is_fitted = False
        
    def create_interaction_features(self, df: pd.DataFrame, max_degree: int = 2) -> pd.DataFrame:
        """
        Create polynomial interaction features.
        
        Args:
            df: Input DataFrame
            max_degree: Maximum degree for polynomial features
            
        Returns:
            DataFrame with interaction features
        """
        df_interactions = df.copy()
        
        # Select numeric columns for interactions
        numeric_cols = df_interactions.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) > 10:  # Limit to prevent explosion of features
            # Select most important numeric features for interactions
            numeric_cols = numeric_cols[:10]
        
        # Create polynomial features
        if 'poly_features' not in self.feature_transformers:
            self.feature_transformers['poly_features'] = PolynomialFeatures(
                degree=max_degree, 
                interaction_only=True, 
                include_bias=False
            )
            poly_features = self.feature_transformers['poly_features'].fit_transform(df_interactions[numeric_cols])
        else:
            poly_features = self.feature_transformers['poly_features'].transform(df_interactions[numeric_cols])
        
        # Get feature names
        feature_names = self.feature_transformers['poly_features'].get_feature_names_out(numeric_cols)
        
        # Create DataFrame with polynomial features
        poly_df = pd.DataFrame(poly_features, columns=feature_names, index=df_interactions.index)
        
        # Combine with original features (excluding the original numeric columns used for interactions)
        other_cols = [col for col in df_interactions.columns if col not in numeric_cols]
        result_df = pd.concat([df_interactions[other_cols], poly_df], axis=1)
        
        logger.info(f"Created interaction features. New shape: {result_df.shape}")
        return result_df
    
    def create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create domain-specific features based on business knowledge.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with domain features
        """
        df_domain = df.copy()
        
        # Credit utilization features
        if 'Credit_Amount' in df_domain.columns and 'Client_Income' in df_domain.columns:
            df_domain['Credit_Income_Ratio'] = df_domain['Credit_Amount'] / (df_domain['Client_Income'] + 1e-6)
            
        # Age-related risk features
        if 'Age_Years' in df_domain.columns:
            df_domain['Age_Risk_Category'] = pd.cut(
                df_domain['Age_Years'], 
                bins=[0, 0.2, 0.5, 0.8, 1.0], 
                labels=['Young', 'Adult', 'Middle', 'Senior']
            ).astype(str)
            
        # Employment stability
        if 'Employed_Years' in df_domain.columns:
            df_domain['Employment_Stability'] = (df_domain['Employed_Years'] > 0.3).astype(int)
            
        # Phone verification features
        phone_cols = [col for col in df_domain.columns if 'phone' in col.lower() or 'Phone' in col]
        if phone_cols:
            df_domain['Phone_Verification_Score'] = df_domain[phone_cols].sum(axis=1)
            
        # Document recency risk
        doc_cols = ['Registration_Days', 'ID_Days', 'Phone_Change']
        available_doc_cols = [col for col in doc_cols if col in df_domain.columns]
        if available_doc_cols:
            df_domain['Document_Recency_Risk'] = df_domain[available_doc_cols].mean(axis=1)
            
        # External score combination
        score_cols = [col for col in df_domain.columns if 'Score_Source' in col]
        if len(score_cols) >= 2:
            df_domain['Combined_External_Score'] = df_domain[score_cols].mean(axis=1)
            df_domain['Score_Variance'] = df_domain[score_cols].var(axis=1)
            
        logger.info(f"Created domain features. New shape: {df_domain.shape}")
        return df_domain
    
    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create statistical features from existing numeric features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with statistical features
        """
        df_stats = df.copy()
        numeric_cols = df_stats.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) > 5:
            # Row-wise statistics
            df_stats['Feature_Mean'] = df_stats[numeric_cols].mean(axis=1)
            df_stats['Feature_Std'] = df_stats[numeric_cols].std(axis=1)
            df_stats['Feature_Median'] = df_stats[numeric_cols].median(axis=1)
            df_stats['Feature_Max'] = df_stats[numeric_cols].max(axis=1)
            df_stats['Feature_Min'] = df_stats[numeric_cols].min(axis=1)
            df_stats['Feature_Range'] = df_stats['Feature_Max'] - df_stats['Feature_Min']
            
            # Percentile features
            df_stats['Feature_Q25'] = df_stats[numeric_cols].quantile(0.25, axis=1)
            df_stats['Feature_Q75'] = df_stats[numeric_cols].quantile(0.75, axis=1)
            df_stats['Feature_IQR'] = df_stats['Feature_Q75'] - df_stats['Feature_Q25']
            
        logger.info(f"Created statistical features. New shape: {df_stats.shape}")
        return df_stats
    
    def select_features_univariate(self, X: pd.DataFrame, y: pd.Series, k: int = 50) -> pd.DataFrame:
        """
        Select features using univariate statistical tests.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            k: Number of features to select
            
        Returns:
            DataFrame with selected features
        """
        if 'univariate_selector' not in self.feature_selectors:
            self.feature_selectors['univariate_selector'] = SelectKBest(
                score_func=f_classif, 
                k=min(k, X.shape[1])
            )
            X_selected = self.feature_selectors['univariate_selector'].fit_transform(X, y)
        else:
            X_selected = self.feature_selectors['univariate_selector'].transform(X)
        
        # Get selected feature names
        selected_mask = self.feature_selectors['univariate_selector'].get_support()
        selected_features = X.columns[selected_mask].tolist()
        
        result_df = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
        
        logger.info(f"Selected {len(selected_features)} features using univariate selection")
        return result_df
    
    def select_features_rfe(self, X: pd.DataFrame, y: pd.Series, n_features: int = 30) -> pd.DataFrame:
        """
        Select features using Recursive Feature Elimination.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            n_features: Number of features to select
            
        Returns:
            DataFrame with selected features
        """
        if 'rfe_selector' not in self.feature_selectors:
            estimator = RandomForestClassifier(n_estimators=50, random_state=42)
            self.feature_selectors['rfe_selector'] = RFE(
                estimator=estimator, 
                n_features_to_select=min(n_features, X.shape[1])
            )
            X_selected = self.feature_selectors['rfe_selector'].fit_transform(X, y)
        else:
            X_selected = self.feature_selectors['rfe_selector'].transform(X)
        
        # Get selected feature names
        selected_mask = self.feature_selectors['rfe_selector'].get_support()
        selected_features = X.columns[selected_mask].tolist()
        
        result_df = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
        
        logger.info(f"Selected {len(selected_features)} features using RFE")
        return result_df
    
    def apply_pca(self, X: pd.DataFrame, n_components: float = 0.95) -> pd.DataFrame:
        """
        Apply Principal Component Analysis for dimensionality reduction.
        
        Args:
            X: Feature DataFrame
            n_components: Number of components or variance ratio to retain
            
        Returns:
            DataFrame with PCA components
        """
        if 'pca_transformer' not in self.feature_transformers:
            self.feature_transformers['pca_transformer'] = PCA(n_components=n_components)
            X_pca = self.feature_transformers['pca_transformer'].fit_transform(X)
        else:
            X_pca = self.feature_transformers['pca_transformer'].transform(X)
        
        # Create column names for PCA components
        n_components_actual = X_pca.shape[1]
        pca_columns = [f'PCA_{i+1}' for i in range(n_components_actual)]
        
        result_df = pd.DataFrame(X_pca, columns=pca_columns, index=X.index)
        
        explained_variance_ratio = self.feature_transformers['pca_transformer'].explained_variance_ratio_
        total_variance = explained_variance_ratio.sum()
        
        logger.info(f"Applied PCA: {n_components_actual} components explaining {total_variance:.3f} variance")
        return result_df
    
    def remove_correlated_features(self, df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
        """
        Remove highly correlated features.
        
        Args:
            df: Input DataFrame
            threshold: Correlation threshold for removal
            
        Returns:
            DataFrame with uncorrelated features
        """
        # Calculate correlation matrix
        corr_matrix = df.corr().abs()
        
        # Find highly correlated pairs
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Find features to remove
        to_remove = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]
        
        # Remove highly correlated features
        df_uncorr = df.drop(columns=to_remove)
        
        logger.info(f"Removed {len(to_remove)} highly correlated features (threshold: {threshold})")
        return df_uncorr
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Fit the feature engineer and transform the data.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Transformed feature DataFrame
        """
        logger.info("Starting feature engineering pipeline...")
        
        X_engineered = X.copy()
        
        # Create new features
        X_engineered = self.create_domain_features(X_engineered)
        X_engineered = self.create_statistical_features(X_engineered)
        
        # Handle categorical features encoding if needed
        categorical_cols = X_engineered.select_dtypes(include=['object']).columns.tolist()
        if categorical_cols:
            for col in categorical_cols:
                X_engineered[col] = pd.Categorical(X_engineered[col]).codes
        
        # Remove highly correlated features
        X_engineered = self.remove_correlated_features(X_engineered)
        
        # Feature selection
        if X_engineered.shape[1] > 50:
            X_engineered = self.select_features_univariate(X_engineered, y, k=50)
        
        if X_engineered.shape[1] > 30:
            X_engineered = self.select_features_rfe(X_engineered, y, n_features=30)
        
        # Store selected features
        self.selected_features = X_engineered.columns.tolist()
        self.is_fitted = True
        
        logger.info(f"Feature engineering completed. Final shape: {X_engineered.shape}")
        return X_engineered
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted feature engineering.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Transformed feature DataFrame
        """
        if not self.is_fitted:
            raise ValueError("FeatureEngineer must be fitted before transforming data")
        
        X_engineered = X.copy()
        
        # Apply the same transformations
        X_engineered = self.create_domain_features(X_engineered)
        X_engineered = self.create_statistical_features(X_engineered)
        
        # Handle categorical features
        categorical_cols = X_engineered.select_dtypes(include=['object']).columns.tolist()
        if categorical_cols:
            for col in categorical_cols:
                X_engineered[col] = pd.Categorical(X_engineered[col]).codes
        
        # Apply feature transformations
        for name, transformer in self.feature_transformers.items():
            if name == 'poly_features':
                continue  # Handled in create_interaction_features
            elif name == 'pca_transformer':
                continue  # Would need special handling
        
        # Apply feature selections
        for name, selector in self.feature_selectors.items():
            if hasattr(selector, 'transform'):
                X_engineered = pd.DataFrame(
                    selector.transform(X_engineered),
                    columns=self.selected_features,
                    index=X_engineered.index
                )
                break
        
        # Ensure same feature order and handle missing features
        X_engineered = X_engineered.reindex(columns=self.selected_features, fill_value=0)
        
        return X_engineered
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from RFE selector.
        
        Returns:
            Dictionary of feature importance scores
        """
        if 'rfe_selector' not in self.feature_selectors:
            return {}
        
        if hasattr(self.feature_selectors['rfe_selector'].estimator_, 'feature_importances_'):
            importance_scores = self.feature_selectors['rfe_selector'].estimator_.feature_importances_
            return dict(zip(self.selected_features, importance_scores))
        
        return {}
    
    def save_feature_engineer(self, save_dir: str) -> None:
        """
        Save fitted feature engineer to disk.
        
        Args:
            save_dir: Directory to save feature engineer
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save feature selectors
        for name, selector in self.feature_selectors.items():
            joblib.dump(selector, os.path.join(save_dir, f"{name}.pkl"))
        
        # Save feature transformers
        for name, transformer in self.feature_transformers.items():
            joblib.dump(transformer, os.path.join(save_dir, f"{name}.pkl"))
        
        # Save selected features and config
        joblib.dump(self.selected_features, os.path.join(save_dir, "selected_features.pkl"))
        joblib.dump(self.config, os.path.join(save_dir, "fe_config.pkl"))
        
        logger.info(f"Feature engineer saved to {save_dir}")
    
    def load_feature_engineer(self, save_dir: str) -> None:
        """
        Load fitted feature engineer from disk.
        
        Args:
            save_dir: Directory containing saved feature engineer
        """
        # Load feature selectors
        for file in os.listdir(save_dir):
            if file.endswith('.pkl') and 'selector' in file:
                name = file.replace('.pkl', '')
                self.feature_selectors[name] = joblib.load(os.path.join(save_dir, file))
        
        # Load feature transformers
        for file in os.listdir(save_dir):
            if file.endswith('.pkl') and ('transformer' in file or 'pca' in file or 'poly' in file):
                name = file.replace('.pkl', '')
                self.feature_transformers[name] = joblib.load(os.path.join(save_dir, file))
        
        # Load selected features and config
        if os.path.exists(os.path.join(save_dir, "selected_features.pkl")):
            self.selected_features = joblib.load(os.path.join(save_dir, "selected_features.pkl"))
        
        if os.path.exists(os.path.join(save_dir, "fe_config.pkl")):
            self.config = joblib.load(os.path.join(save_dir, "fe_config.pkl"))
        
        self.is_fitted = True
        logger.info(f"Feature engineer loaded from {save_dir}")
    
    def get_feature_info(self) -> Dict[str, Any]:
        """
        Get information about engineered features.
        
        Returns:
            Dictionary containing feature information
        """
        return {
            'selected_features': self.selected_features,
            'num_features': len(self.selected_features),
            'feature_selectors': list(self.feature_selectors.keys()),
            'feature_transformers': list(self.feature_transformers.keys()),
            'is_fitted': self.is_fitted,
            'feature_importance': self.get_feature_importance()
        }