"""
Data processing module for loan default prediction.

This module handles data cleaning, preprocessing, transformation, and encoding
for the loan default prediction pipeline.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import logging
import joblib
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Comprehensive data processing class for loan default prediction.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the DataProcessor.
        
        Args:
            config: Configuration dictionary for processing parameters
        """
        self.config = config or {}
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        self.feature_names = []
        self.is_fitted = False
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Loaded DataFrame
        """
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Successfully loaded data from {file_path}")
            logger.info(f"Data shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {str(e)}")
            raise
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the raw dataset.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        df_cleaned = df.copy()
        
        # Remove duplicates
        initial_shape = df_cleaned.shape
        df_cleaned = df_cleaned.drop_duplicates()
        logger.info(f"Removed {initial_shape[0] - df_cleaned.shape[0]} duplicate rows")
        
        # Handle negative values (based on domain knowledge)
        # Convert negative employment days, age days etc. to positive
        negative_cols = ['Employed_Days', 'Age_Days', 'Registration_Days', 'ID_Days']
        for col in negative_cols:
            if col in df_cleaned.columns:
                df_cleaned[col] = df_cleaned[col].abs()
        
        # Handle extreme outliers (values that are clearly erroneous)
        # This would be customized based on business rules
        
        logger.info("Data cleaning completed")
        return df_cleaned
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create new features from existing ones.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new features
        """
        df_featured = df.copy()
        
        # Create age-related features
        if 'Age_Days' in df_featured.columns:
            df_featured['Age_Years'] = df_featured['Age_Days'] / 365.25
            
        # Create employment features
        if 'Employed_Days' in df_featured.columns:
            df_featured['Employed_Years'] = df_featured['Employed_Days'] / 365.25
            
        # Create registration features
        if 'Registration_Days' in df_featured.columns:
            df_featured['Registration_Years'] = df_featured['Registration_Days'] / 365.25
            
        # Create ID features
        if 'ID_Days' in df_featured.columns:
            df_featured['ID_Years'] = df_featured['ID_Days'] / 365.25
            
        # Income to credit ratio
        if 'Client_Income' in df_featured.columns and 'Credit_Amount' in df_featured.columns:
            df_featured['Income_Credit_Ratio'] = df_featured['Client_Income'] / (df_featured['Credit_Amount'] + 1e-6)
            
        # Credit to annuity ratio
        if 'Credit_Amount' in df_featured.columns and 'Loan_Annuity' in df_featured.columns:
            df_featured['Credit_Annuity_Ratio'] = df_featured['Credit_Amount'] / (df_featured['Loan_Annuity'] + 1e-6)
        
        logger.info(f"Created features. New shape: {df_featured.shape}")
        return df_featured
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'median') -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            strategy: Imputation strategy ('mean', 'median', 'mode', 'constant')
            
        Returns:
            DataFrame with imputed values
        """
        df_imputed = df.copy()
        
        # Separate numeric and categorical columns
        numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_imputed.select_dtypes(include=['object']).columns.tolist()
        
        # Impute numeric columns
        if numeric_cols:
            if 'numeric_imputer' not in self.imputers:
                self.imputers['numeric_imputer'] = SimpleImputer(strategy=strategy)
                df_imputed[numeric_cols] = self.imputers['numeric_imputer'].fit_transform(df_imputed[numeric_cols])
            else:
                df_imputed[numeric_cols] = self.imputers['numeric_imputer'].transform(df_imputed[numeric_cols])
        
        # Impute categorical columns
        if categorical_cols:
            if 'categorical_imputer' not in self.imputers:
                self.imputers['categorical_imputer'] = SimpleImputer(strategy='most_frequent')
                df_imputed[categorical_cols] = self.imputers['categorical_imputer'].fit_transform(df_imputed[categorical_cols])
            else:
                df_imputed[categorical_cols] = self.imputers['categorical_imputer'].transform(df_imputed[categorical_cols])
        
        logger.info("Missing value imputation completed")
        return df_imputed
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded categorical features
        """
        df_encoded = df.copy()
        categorical_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
        
        for col in categorical_cols:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                df_encoded[col] = self.encoders[col].fit_transform(df_encoded[col].astype(str))
            else:
                df_encoded[col] = self.encoders[col].transform(df_encoded[col].astype(str))
        
        logger.info(f"Encoded {len(categorical_cols)} categorical columns")
        return df_encoded
    
    def scale_features(self, df: pd.DataFrame, exclude_cols: List[str] = None) -> pd.DataFrame:
        """
        Scale numerical features using RobustScaler.
        
        Args:
            df: Input DataFrame
            exclude_cols: Columns to exclude from scaling
            
        Returns:
            DataFrame with scaled features
        """
        df_scaled = df.copy()
        exclude_cols = exclude_cols or []
        
        # Get numeric columns excluding target and specified columns
        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns.tolist()
        cols_to_scale = [col for col in numeric_cols if col not in exclude_cols]
        
        if cols_to_scale:
            if 'feature_scaler' not in self.scalers:
                self.scalers['feature_scaler'] = RobustScaler()
                df_scaled[cols_to_scale] = self.scalers['feature_scaler'].fit_transform(df_scaled[cols_to_scale])
            else:
                df_scaled[cols_to_scale] = self.scalers['feature_scaler'].transform(df_scaled[cols_to_scale])
        
        logger.info(f"Scaled {len(cols_to_scale)} numeric columns")
        return df_scaled
    
    def fit_transform(self, df: pd.DataFrame, target_col: str = 'Default') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit the processor and transform the data.
        
        Args:
            df: Input DataFrame
            target_col: Name of the target column
            
        Returns:
            Tuple of (processed features, target)
        """
        logger.info("Starting data processing pipeline...")
        
        # Separate features and target
        if target_col in df.columns:
            target = df[target_col].copy()
            features = df.drop(columns=[target_col])
        else:
            target = None
            features = df.copy()
        
        # Apply processing steps
        features = self.clean_data(features)
        features = self.create_features(features)
        features = self.handle_missing_values(features)
        features = self.encode_categorical_features(features)
        features = self.scale_features(features)
        
        # Store feature names
        self.feature_names = features.columns.tolist()
        self.is_fitted = True
        
        logger.info("Data processing pipeline completed")
        return features, target
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted processors.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Processed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Processor must be fitted before transforming data")
        
        features = df.copy()
        
        # Apply the same processing steps
        features = self.clean_data(features)
        features = self.create_features(features)
        features = self.handle_missing_values(features)
        features = self.encode_categorical_features(features)
        features = self.scale_features(features)
        
        # Ensure same feature order
        features = features.reindex(columns=self.feature_names, fill_value=0)
        
        return features
    
    def save_processors(self, save_dir: str) -> None:
        """
        Save fitted processors to disk.
        
        Args:
            save_dir: Directory to save processors
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save scalers
        for name, scaler in self.scalers.items():
            joblib.dump(scaler, os.path.join(save_dir, f"{name}.pkl"))
        
        # Save encoders
        for name, encoder in self.encoders.items():
            joblib.dump(encoder, os.path.join(save_dir, f"encoder_{name}.pkl"))
        
        # Save imputers
        for name, imputer in self.imputers.items():
            joblib.dump(imputer, os.path.join(save_dir, f"{name}.pkl"))
        
        # Save feature names and config
        joblib.dump(self.feature_names, os.path.join(save_dir, "feature_names.pkl"))
        joblib.dump(self.config, os.path.join(save_dir, "config.pkl"))
        
        logger.info(f"Processors saved to {save_dir}")
    
    def load_processors(self, save_dir: str) -> None:
        """
        Load fitted processors from disk.
        
        Args:
            save_dir: Directory containing saved processors
        """
        # Load scalers
        for file in os.listdir(save_dir):
            if file.endswith('.pkl') and 'scaler' in file:
                name = file.replace('.pkl', '')
                self.scalers[name] = joblib.load(os.path.join(save_dir, file))
        
        # Load encoders
        for file in os.listdir(save_dir):
            if file.startswith('encoder_') and file.endswith('.pkl'):
                name = file.replace('encoder_', '').replace('.pkl', '')
                self.encoders[name] = joblib.load(os.path.join(save_dir, file))
        
        # Load imputers
        for file in os.listdir(save_dir):
            if file.endswith('.pkl') and 'imputer' in file:
                name = file.replace('.pkl', '')
                self.imputers[name] = joblib.load(os.path.join(save_dir, file))
        
        # Load feature names and config
        if os.path.exists(os.path.join(save_dir, "feature_names.pkl")):
            self.feature_names = joblib.load(os.path.join(save_dir, "feature_names.pkl"))
        
        if os.path.exists(os.path.join(save_dir, "config.pkl")):
            self.config = joblib.load(os.path.join(save_dir, "config.pkl"))
        
        self.is_fitted = True
        logger.info(f"Processors loaded from {save_dir}")
    
    def get_feature_info(self) -> Dict[str, Any]:
        """
        Get information about processed features.
        
        Returns:
            Dictionary containing feature information
        """
        return {
            'feature_names': self.feature_names,
            'num_features': len(self.feature_names),
            'scalers': list(self.scalers.keys()),
            'encoders': list(self.encoders.keys()),
            'imputers': list(self.imputers.keys()),
            'is_fitted': self.is_fitted
        }