#!/usr/bin/env python3
"""
Test script for Loan Default Prediction API
Demonstrates how to use the FastAPI endpoints
"""

import requests
import json
from datetime import datetime

# API base URL
BASE_URL = "http://localhost:8001"

def test_health_check():
    """Test the health check endpoint"""
    print("Testing health check...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print("-" * 50)

def test_model_info():
    """Test the model info endpoint"""
    print("Testing model info...")
    response = requests.get(f"{BASE_URL}/model-info")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print("-" * 50)

def test_example_request():
    """Get and test example request"""
    print("Getting example request...")
    response = requests.get(f"{BASE_URL}/predict/example")
    example_data = response.json()["example_request"]
    print(f"Example data: {json.dumps(example_data, indent=2)}")
    print("-" * 50)
    return example_data

def test_single_prediction(data):
    """Test single prediction"""
    print("Testing single prediction...")
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print("-" * 50)

def test_batch_prediction():
    """Test batch prediction"""
    print("Testing batch prediction...")
    
    # Create sample batch data
    batch_data = {
        "applications": [
            {
                "client_income": 150000.0,
                "car_owned": 1,
                "bike_owned": 0,
                "active_loan": 0,
                "house_own": 1,
                "child_count": 2,
                "credit_amount": 500000.0,
                "loan_annuity": 25000.0,
                "loan_contract_type": "CL",
                "client_income_type": "Working",
                "client_education": "Higher education",
                "client_marital_status": "M",
                "client_gender": "M",
                "client_housing_type": "House / apartment",
                "age_days": 12000,
                "employed_days": -2000,
                "population_region_relative": 0.035,
                "registration_days": 0,
                "id_days": -3000,
                "own_house_age": 0.83,
                "mobile_tag": 1,
                "homephone_tag": 0,
                "workphone_working": 1,
                "client_occupation": "Core staff",
                "client_family_members": 4,
                "client_city_rating": 2,
                "type_organization": "Business Entity Type 3",
                "application_process_day": 1,
                "application_process_hour": 10,
                "client_permanent_match_tag": 1,
                "client_contact_work_tag": 1,
                "score_source_1": 0.25,
                "score_source_2": 0.25,
                "score_source_3": 0.044,
                "social_circle_default": 0,
                "phone_change": 0,
                "credit_bureau": 3,
                "accompany_client": "Unaccompanied"
            },
            {
                "client_income": 80000.0,
                "car_owned": 0,
                "bike_owned": 1,
                "active_loan": 1,
                "house_own": 0,
                "child_count": 0,
                "credit_amount": 200000.0,
                "loan_annuity": 15000.0,
                "loan_contract_type": "RL",
                "client_income_type": "Working",
                "client_education": "Secondary / special",
                "client_marital_status": "S",
                "client_gender": "F",
                "client_housing_type": "Rented apartment",
                "age_days": 8000,
                "employed_days": -1000,
                "population_region_relative": 0.02,
                "registration_days": -100,
                "id_days": -2000,
                "own_house_age": 0.0,
                "mobile_tag": 1,
                "homephone_tag": 1,
                "workphone_working": 0,
                "client_occupation": "Sales staff",
                "client_family_members": 2,
                "client_city_rating": 1,
                "type_organization": "Self-employed",
                "application_process_day": 5,
                "application_process_hour": 14,
                "client_permanent_match_tag": 0,
                "client_contact_work_tag": 0,
                "score_source_1": 0.15,
                "score_source_2": 0.18,
                "score_source_3": 0.032,
                "social_circle_default": 2,
                "phone_change": -200,
                "credit_bureau": 8,
                "accompany_client": "Group of people"
            }
        ]
    }
    
    response = requests.post(f"{BASE_URL}/predict/batch", json=batch_data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print("-" * 50)

def create_custom_application():
    """Create a custom application for testing"""
    print("Creating custom high-risk application...")
    
    high_risk_app = {
        "client_income": 30000.0,  # Low income
        "car_owned": 0,
        "bike_owned": 0,
        "active_loan": 1,  # Has active loan
        "house_own": 0,  # No house
        "child_count": 3,  # Multiple children
        "credit_amount": 400000.0,  # High credit amount relative to income
        "loan_annuity": 20000.0,  # High annuity relative to income
        "loan_contract_type": "CL",
        "client_income_type": "Working",
        "client_education": "Lower secondary",
        "client_marital_status": "D",  # Divorced
        "client_gender": "F",
        "client_housing_type": "With parents",
        "age_days": 7000,  # Young age
        "employed_days": -500,  # Recently employed
        "population_region_relative": 0.01,  # Low population area
        "registration_days": -50,
        "id_days": -1000,
        "own_house_age": 0.0,
        "mobile_tag": 0,  # No mobile
        "homephone_tag": 0,  # No home phone
        "workphone_working": 0,  # Work phone not working
        "client_occupation": "Laborers",
        "client_family_members": 5,
        "client_city_rating": 1,  # Poor city rating
        "type_organization": "Other",
        "application_process_day": 6,
        "application_process_hour": 23,
        "client_permanent_match_tag": 0,  # Address mismatch
        "client_contact_work_tag": 0,  # Work address mismatch
        "score_source_1": 0.05,  # Low scores
        "score_source_2": 0.08,
        "score_source_3": 0.02,
        "social_circle_default": 5,  # Many defaults in social circle
        "phone_change": -30,  # Recent phone change
        "credit_bureau": 15,  # Many credit inquiries
        "accompany_client": "Unaccompanied"
    }
    
    return high_risk_app

def main():
    """Run all tests"""
    print("Starting Loan Default Prediction API Tests")
    print("=" * 60)
    
    try:
        # Test health check
        test_health_check()
        
        # Test model info
        test_model_info()
        
        # Get example request
        example_data = test_example_request()
        
        # Test single prediction with example data
        test_single_prediction(example_data)
        
        # Test single prediction with high-risk application
        high_risk_app = create_custom_application()
        print("Testing high-risk application prediction...")
        test_single_prediction(high_risk_app)
        
        # Test batch prediction
        test_batch_prediction()
        
        print("All tests completed successfully!")
        
    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to API. Make sure the server is running on http://localhost:8001")
    except Exception as e:
        print(f"ERROR: {str(e)}")

if __name__ == "__main__":
    main()