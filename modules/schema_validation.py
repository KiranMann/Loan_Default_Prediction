"""
Schema validation module using Pydantic for loan default prediction data.

This module defines data schemas for input validation, ensuring data quality
and consistency throughout the ML pipeline.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, validator
import pandas as pd
import numpy as np


class LoanDataSchema(BaseModel):
    """Schema for loan application data validation."""
    
    # Core features based on processed data
    Score_Source_2: float = Field(..., ge=0, le=1, description="Normalized score from source 2")
    Score_Source_3: float = Field(..., ge=0, le=1, description="Normalized score from source 3")
    Credit_Amount: float = Field(..., ge=0, le=1, description="Normalized credit amount")
    Employed_Years: float = Field(..., ge=0, le=1, description="Normalized employment years")
    Employed_Days: float = Field(..., ge=0, le=1, description="Normalized employment days")
    Loan_Annuity: float = Field(..., ge=0, le=1, description="Normalized loan annuity")
    Phone_Change: float = Field(..., ge=0, le=1, description="Normalized phone change days")
    Age_Years: float = Field(..., ge=0, le=1, description="Normalized age in years")
    Age_Days: float = Field(..., ge=0, le=1, description="Normalized age in days")
    Registration_Days: float = Field(..., ge=0, le=1, description="Normalized registration days")
    Registration_Years: float = Field(..., ge=0, le=1, description="Normalized registration years")
    ID_Days: float = Field(..., ge=0, le=1, description="Normalized ID change days")
    ID_Years: float = Field(..., ge=0, le=1, description="Normalized ID change years")
    Population_Region_Relative: float = Field(..., ge=0, le=1, description="Relative population density")
    Client_Income: float = Field(..., ge=0, le=1, description="Normalized client income")
    
    @validator('*', pre=True)
    def validate_numeric(cls, v):
        """Validate that all values are numeric and handle NaN."""
        if v is None or (isinstance(v, float) and np.isnan(v)):
            raise ValueError("Field cannot be null or NaN")
        return float(v)

    class Config:
        extra = "forbid"  # Don't allow extra fields


class PredictionRequest(BaseModel):
    """Schema for prediction API requests."""
    
    data: List[LoanDataSchema] = Field(..., description="List of loan applications for prediction")
    model_version: Optional[str] = Field("latest", description="Model version to use for prediction")
    
    @validator('data')
    def validate_data_not_empty(cls, v):
        """Ensure data list is not empty."""
        if not v:
            raise ValueError("Data list cannot be empty")
        return v


class PredictionResponse(BaseModel):
    """Schema for prediction API responses."""
    
    predictions: List[int] = Field(..., description="Binary predictions (0: no default, 1: default)")
    probabilities: List[float] = Field(..., description="Probability of default")
    model_version: str = Field(..., description="Version of model used")
    timestamp: str = Field(..., description="Prediction timestamp")
    
    @validator('predictions')
    def validate_predictions(cls, v):
        """Validate predictions are binary."""
        if not all(pred in [0, 1] for pred in v):
            raise ValueError("Predictions must be binary (0 or 1)")
        return v
    
    @validator('probabilities')
    def validate_probabilities(cls, v):
        """Validate probabilities are between 0 and 1."""
        if not all(0 <= prob <= 1 for prob in v):
            raise ValueError("Probabilities must be between 0 and 1")
        return v


class DataQualityReport(BaseModel):
    """Schema for data quality assessment reports."""
    
    total_records: int = Field(..., ge=0, description="Total number of records")
    missing_values: Dict[str, int] = Field(..., description="Missing values per column")
    data_types: Dict[str, str] = Field(..., description="Data types per column")
    outliers: Dict[str, int] = Field(..., description="Outlier count per column")
    duplicate_records: int = Field(..., ge=0, description="Number of duplicate records")
    quality_score: float = Field(..., ge=0, le=1, description="Overall data quality score")
    recommendations: List[str] = Field(..., description="Data quality improvement recommendations")


class ModelMetrics(BaseModel):
    """Schema for model performance metrics."""
    
    accuracy: float = Field(..., ge=0, le=1, description="Model accuracy")
    precision: float = Field(..., ge=0, le=1, description="Model precision")
    recall: float = Field(..., ge=0, le=1, description="Model recall")
    f1_score: float = Field(..., ge=0, le=1, description="F1 score")
    roc_auc: float = Field(..., ge=0, le=1, description="ROC AUC score")
    confusion_matrix: List[List[int]] = Field(..., description="Confusion matrix")
    
    @validator('confusion_matrix')
    def validate_confusion_matrix(cls, v):
        """Validate confusion matrix structure."""
        if len(v) != 2 or not all(len(row) == 2 for row in v):
            raise ValueError("Confusion matrix must be 2x2")
        return v


def validate_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate a pandas DataFrame against the LoanDataSchema.
    
    Args:
        df: Input DataFrame to validate
        
    Returns:
        Dict containing validation results
    """
    validation_results = {
        'is_valid': True,
        'errors': [],
        'warnings': [],
        'processed_records': 0
    }
    
    try:
        # Check if all required columns are present
        required_columns = set(LoanDataSchema.__fields__.keys())
        df_columns = set(df.columns)
        
        missing_columns = required_columns - df_columns
        if missing_columns:
            validation_results['is_valid'] = False
            validation_results['errors'].append(f"Missing required columns: {missing_columns}")
            return validation_results
        
        # Validate each row
        for idx, row in df.iterrows():
            try:
                LoanDataSchema(**row.to_dict())
                validation_results['processed_records'] += 1
            except Exception as e:
                validation_results['errors'].append(f"Row {idx}: {str(e)}")
                validation_results['is_valid'] = False
        
        # Check for potential issues
        if df.isnull().any().any():
            validation_results['warnings'].append("DataFrame contains null values")
        
        if df.duplicated().any():
            validation_results['warnings'].append("DataFrame contains duplicate rows")
            
    except Exception as e:
        validation_results['is_valid'] = False
        validation_results['errors'].append(f"Validation error: {str(e)}")
    
    return validation_results