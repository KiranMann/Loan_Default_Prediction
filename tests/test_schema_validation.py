"""
Test module for schema validation functionality.
"""

import pytest
import pandas as pd
import numpy as np
from modules.schema_validation import (
    LoanDataSchema, 
    PredictionRequest, 
    PredictionResponse,
    validate_dataframe
)
from pydantic import ValidationError


class TestLoanDataSchema:
    """Test cases for LoanDataSchema."""
    
    def test_valid_loan_data(self):
        """Test valid loan data schema."""
        valid_data = {
            'Score_Source_2': 0.5,
            'Score_Source_3': 0.7,
            'Credit_Amount': 0.3,
            'Employed_Years': 0.8,
            'Employed_Days': 0.8,
            'Loan_Annuity': 0.4,
            'Phone_Change': 0.2,
            'Age_Years': 0.6,
            'Age_Days': 0.6,
            'Registration_Days': 0.3,
            'Registration_Years': 0.3,
            'ID_Days': 0.4,
            'ID_Years': 0.4,
            'Population_Region_Relative': 0.7,
            'Client_Income': 0.5
        }
        
        schema = LoanDataSchema(**valid_data)
        assert schema.Score_Source_2 == 0.5
        assert schema.Credit_Amount == 0.3
    
    def test_invalid_loan_data_out_of_range(self):
        """Test invalid loan data with out of range values."""
        invalid_data = {
            'Score_Source_2': 1.5,  # Out of range
            'Score_Source_3': 0.7,
            'Credit_Amount': 0.3,
            'Employed_Years': 0.8,
            'Employed_Days': 0.8,
            'Loan_Annuity': 0.4,
            'Phone_Change': 0.2,
            'Age_Years': 0.6,
            'Age_Days': 0.6,
            'Registration_Days': 0.3,
            'Registration_Years': 0.3,
            'ID_Days': 0.4,
            'ID_Years': 0.4,
            'Population_Region_Relative': 0.7,
            'Client_Income': 0.5
        }
        
        with pytest.raises(ValidationError):
            LoanDataSchema(**invalid_data)
    
    def test_missing_required_field(self):
        """Test missing required field."""
        incomplete_data = {
            'Score_Source_2': 0.5,
            # Missing Score_Source_3
            'Credit_Amount': 0.3,
            'Employed_Years': 0.8,
            'Employed_Days': 0.8,
            'Loan_Annuity': 0.4,
            'Phone_Change': 0.2,
            'Age_Years': 0.6,
            'Age_Days': 0.6,
            'Registration_Days': 0.3,
            'Registration_Years': 0.3,
            'ID_Days': 0.4,
            'ID_Years': 0.4,
            'Population_Region_Relative': 0.7,
            'Client_Income': 0.5
        }
        
        with pytest.raises(ValidationError):
            LoanDataSchema(**incomplete_data)


class TestPredictionRequest:
    """Test cases for PredictionRequest."""
    
    def create_valid_loan_data(self):
        """Helper to create valid loan data."""
        return {
            'Score_Source_2': 0.5,
            'Score_Source_3': 0.7,
            'Credit_Amount': 0.3,
            'Employed_Years': 0.8,
            'Employed_Days': 0.8,
            'Loan_Annuity': 0.4,
            'Phone_Change': 0.2,
            'Age_Years': 0.6,
            'Age_Days': 0.6,
            'Registration_Days': 0.3,
            'Registration_Years': 0.3,
            'ID_Days': 0.4,
            'ID_Years': 0.4,
            'Population_Region_Relative': 0.7,
            'Client_Income': 0.5
        }
    
    def test_valid_prediction_request(self):
        """Test valid prediction request."""
        loan_data = LoanDataSchema(**self.create_valid_loan_data())
        request = PredictionRequest(
            data=[loan_data],
            model_version="v1.0"
        )
        
        assert len(request.data) == 1
        assert request.model_version == "v1.0"
    
    def test_empty_data_list(self):
        """Test empty data list."""
        with pytest.raises(ValidationError):
            PredictionRequest(data=[], model_version="v1.0")


class TestPredictionResponse:
    """Test cases for PredictionResponse."""
    
    def test_valid_prediction_response(self):
        """Test valid prediction response."""
        response = PredictionResponse(
            predictions=[0, 1, 0],
            probabilities=[0.2, 0.8, 0.3],
            model_version="v1.0",
            timestamp="2024-01-01T00:00:00"
        )
        
        assert response.predictions == [0, 1, 0]
        assert response.probabilities == [0.2, 0.8, 0.3]
    
    def test_invalid_predictions(self):
        """Test invalid predictions (not binary)."""
        with pytest.raises(ValidationError):
            PredictionResponse(
                predictions=[0, 2, 0],  # Invalid: not binary
                probabilities=[0.2, 0.8, 0.3],
                model_version="v1.0",
                timestamp="2024-01-01T00:00:00"
            )
    
    def test_invalid_probabilities(self):
        """Test invalid probabilities (out of range)."""
        with pytest.raises(ValidationError):
            PredictionResponse(
                predictions=[0, 1, 0],
                probabilities=[0.2, 1.5, 0.3],  # Invalid: > 1
                model_version="v1.0",
                timestamp="2024-01-01T00:00:00"
            )


class TestValidateDataframe:
    """Test cases for validate_dataframe function."""
    
    def create_valid_dataframe(self):
        """Helper to create valid DataFrame."""
        data = {
            'Score_Source_2': [0.5, 0.3, 0.8],
            'Score_Source_3': [0.7, 0.4, 0.9],
            'Credit_Amount': [0.3, 0.2, 0.6],
            'Employed_Years': [0.8, 0.5, 0.7],
            'Employed_Days': [0.8, 0.5, 0.7],
            'Loan_Annuity': [0.4, 0.3, 0.5],
            'Phone_Change': [0.2, 0.1, 0.3],
            'Age_Years': [0.6, 0.4, 0.8],
            'Age_Days': [0.6, 0.4, 0.8],
            'Registration_Days': [0.3, 0.2, 0.4],
            'Registration_Years': [0.3, 0.2, 0.4],
            'ID_Days': [0.4, 0.3, 0.5],
            'ID_Years': [0.4, 0.3, 0.5],
            'Population_Region_Relative': [0.7, 0.6, 0.8],
            'Client_Income': [0.5, 0.4, 0.6]
        }
        return pd.DataFrame(data)
    
    def test_valid_dataframe(self):
        """Test validation of valid DataFrame."""
        df = self.create_valid_dataframe()
        results = validate_dataframe(df)
        
        assert results['is_valid'] == True
        assert results['processed_records'] == 3
        assert len(results['errors']) == 0
    
    def test_missing_columns(self):
        """Test DataFrame with missing columns."""
        df = pd.DataFrame({'Score_Source_2': [0.5, 0.3]})  # Missing most columns
        results = validate_dataframe(df)
        
        assert results['is_valid'] == False
        assert 'Missing required columns' in str(results['errors'])
    
    def test_dataframe_with_nulls(self):
        """Test DataFrame with null values."""
        df = self.create_valid_dataframe()
        df.loc[0, 'Score_Source_2'] = np.nan
        
        results = validate_dataframe(df)
        
        assert results['is_valid'] == False
        assert len(results['errors']) > 0
    
    def test_dataframe_with_out_of_range_values(self):
        """Test DataFrame with out of range values."""
        df = self.create_valid_dataframe()
        df.loc[0, 'Score_Source_2'] = 1.5  # Out of range
        
        results = validate_dataframe(df)
        
        assert results['is_valid'] == False
        assert len(results['errors']) > 0


if __name__ == '__main__':
    pytest.main([__file__])