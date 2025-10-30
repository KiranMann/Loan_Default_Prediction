#!/usr/bin/env python3
"""
Simple Python client for the Loan Default Prediction API
Demonstrates how to use the API from Python applications
"""

import requests
import json
from typing import Dict, List, Any

class LoanPredictionClient:
    """Client for the Loan Default Prediction API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')
    
    def health_check(self) -> Dict[str, Any]:
        """Check if the API is healthy"""
        try:
            response = requests.get(f"{self.base_url}/")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise Exception(f"Health check failed: {e}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        try:
            response = requests.get(f"{self.base_url}/model/info")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise Exception(f"Failed to get model info: {e}")
    
    def predict_single(self, loan_data: Dict[str, float]) -> Dict[str, Any]:
        """
        Predict default probability for a single loan application
        
        Args:
            loan_data: Dictionary containing loan application features
            
        Returns:
            Dictionary with prediction results
        """
        try:
            response = requests.post(
                f"{self.base_url}/predict",
                headers={"Content-Type": "application/json"},
                json=loan_data
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise Exception(f"Prediction failed: {e}")
    
    def predict_batch(self, loan_applications: List[Dict[str, float]]) -> Dict[str, Any]:
        """
        Predict default probability for multiple loan applications
        
        Args:
            loan_applications: List of dictionaries containing loan application features
            
        Returns:
            Dictionary with batch prediction results
        """
        if len(loan_applications) > 100:
            raise ValueError("Batch size cannot exceed 100 applications")
        
        try:
            response = requests.post(
                f"{self.base_url}/predict/batch",
                headers={"Content-Type": "application/json"},
                json=loan_applications
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise Exception(f"Batch prediction failed: {e}")

def create_sample_application() -> Dict[str, float]:
    """Create a sample loan application for testing"""
    return {
        "Score_Source_2": 0.5,
        "Score_Source_3": 0.4,
        "Credit_Amount": 300000.0,
        "Employed_Years": 7.0,
        "Employed_Days": -2555,
        "Loan_Annuity": 15000.0,
        "Phone_Change": 1,
        "Age_Years": 38.0,
        "Age_Days": 13870,
        "Registration_Days": -500,
        "Registration_Years": 1.4,
        "ID_Days": -4000,
        "ID_Years": 11.0,
        "Population_Region_Relative": 0.042,
        "Client_Income": 180000.0
    }

def main():
    """Example usage of the client"""
    print("Loan Default Prediction API Client Example")
    print("=" * 50)
    
    # Initialize client
    client = LoanPredictionClient()
    
    try:
        # Health check
        print("1. Checking API health...")
        health = client.health_check()
        print(f"   Status: {health['status']}")
        print(f"   Version: {health['version']}")
        print(f"   Model loaded: {health['model_loaded']}")
        
        # Model info
        print("\n2. Getting model information...")
        model_info = client.get_model_info()
        print(f"   Model type: {model_info['model_type']}")
        print(f"   Feature count: {model_info['feature_count']}")
        
        # Single prediction
        print("\n3. Making single prediction...")
        sample_app = create_sample_application()
        result = client.predict_single(sample_app)
        
        prediction_text = "Will Default" if result['prediction'] == 1 else "Will Not Default"
        print(f"   Prediction: {prediction_text}")
        print(f"   Probability: {result['probability']:.4f}")
        print(f"   Risk Level: {result['risk_level']}")
        print(f"   Confidence: {result['confidence']:.4f}")
        
        # Batch prediction
        print("\n4. Making batch prediction...")
        # Create multiple applications with different risk profiles
        high_risk_app = {
            "Score_Source_2": 0.1,
            "Score_Source_3": 0.05,
            "Credit_Amount": 800000.0,
            "Employed_Years": 1.0,
            "Employed_Days": -365,
            "Loan_Annuity": 50000.0,
            "Phone_Change": 3,
            "Age_Years": 25.0,
            "Age_Days": 9125,
            "Registration_Days": -100,
            "Registration_Years": 0.3,
            "ID_Days": -1000,
            "ID_Years": 2.7,
            "Population_Region_Relative": 0.01,
            "Client_Income": 80000.0
        }
        
        low_risk_app = {
            "Score_Source_2": 0.9,
            "Score_Source_3": 0.8,
            "Credit_Amount": 150000.0,
            "Employed_Years": 15.0,
            "Employed_Days": -5475,
            "Loan_Annuity": 12000.0,
            "Phone_Change": 0,
            "Age_Years": 45.0,
            "Age_Days": 16425,
            "Registration_Days": -2000,
            "Registration_Years": 5.5,
            "ID_Days": -7000,
            "ID_Years": 19.2,
            "Population_Region_Relative": 0.08,
            "Client_Income": 350000.0
        }
        
        batch_result = client.predict_batch([high_risk_app, sample_app, low_risk_app])
        
        print(f"   Processed {batch_result['batch_size']} applications:")
        for pred in batch_result['predictions']:
            pred_text = "Will Default" if pred['prediction'] == 1 else "Will Not Default"
            print(f"   Application {pred['index'] + 1}: {pred_text} ({pred['risk_level']} risk, {pred['probability']:.4f})")
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the API server is running on http://localhost:8000")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())