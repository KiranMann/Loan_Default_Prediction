#!/usr/bin/env python3
"""
Comprehensive test script for the Loan Default Prediction API
Tests all endpoints with various scenarios
"""

import requests
import json
import time
from datetime import datetime

# API base URL
BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint"""
    print("Testing health check endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Health check failed: {e}")
        return False

def test_model_info():
    """Test the model info endpoint"""
    print("\nTesting model info endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/model/info")
        print(f"Status: {response.status_code}")
        data = response.json()
        print(f"Model Type: {data['model_type']}")
        print(f"Feature Count: {data['feature_count']}")
        print(f"Features: {data['features']}")
        return response.status_code == 200
    except Exception as e:
        print(f"Model info test failed: {e}")
        return False

def test_single_prediction():
    """Test single prediction endpoint"""
    print("\nTesting single prediction endpoint...")
    
    # High-risk scenario
    high_risk_data = {
        "Score_Source_2": 0.25,
        "Score_Source_3": 0.044,
        "Credit_Amount": 500000.0,
        "Employed_Years": 5.5,
        "Employed_Days": -2000,
        "Loan_Annuity": 25000.0,
        "Phone_Change": 0,
        "Age_Years": 32.9,
        "Age_Days": 12000,
        "Registration_Days": 0,
        "Registration_Years": 0.0,
        "ID_Days": -3000,
        "ID_Years": 8.2,
        "Population_Region_Relative": 0.035,
        "Client_Income": 150000.0
    }
    
    # Low-risk scenario
    low_risk_data = {
        "Score_Source_2": 0.8,
        "Score_Source_3": 0.7,
        "Credit_Amount": 100000.0,
        "Employed_Years": 10.0,
        "Employed_Days": -3650,
        "Loan_Annuity": 8000.0,
        "Phone_Change": 0,
        "Age_Years": 45.0,
        "Age_Days": 16425,
        "Registration_Days": -1000,
        "Registration_Years": 2.7,
        "ID_Days": -5000,
        "ID_Years": 13.7,
        "Population_Region_Relative": 0.05,
        "Client_Income": 250000.0
    }
    
    test_cases = [
        ("High Risk", high_risk_data),
        ("Low Risk", low_risk_data)
    ]
    
    success_count = 0
    for test_name, data in test_cases:
        try:
            print(f"\n  Testing {test_name} scenario...")
            response = requests.post(
                f"{BASE_URL}/predict",
                headers={"Content-Type": "application/json"},
                json=data
            )
            print(f"  Status: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"  Prediction: {result['prediction']} ({'Default' if result['prediction'] == 1 else 'No Default'})")
                print(f"  Probability: {result['probability']:.4f}")
                print(f"  Risk Level: {result['risk_level']}")
                print(f"  Confidence: {result['confidence']:.4f}")
                success_count += 1
            else:
                print(f"  Error: {response.text}")
        except Exception as e:
            print(f"  Test failed: {e}")
    
    return success_count == len(test_cases)

def test_batch_prediction():
    """Test batch prediction endpoint"""
    print("\nTesting batch prediction endpoint...")
    
    batch_data = [
        {
            "Score_Source_2": 0.25,
            "Score_Source_3": 0.044,
            "Credit_Amount": 500000.0,
            "Employed_Years": 5.5,
            "Employed_Days": -2000,
            "Loan_Annuity": 25000.0,
            "Phone_Change": 0,
            "Age_Years": 32.9,
            "Age_Days": 12000,
            "Registration_Days": 0,
            "Registration_Years": 0.0,
            "ID_Days": -3000,
            "ID_Years": 8.2,
            "Population_Region_Relative": 0.035,
            "Client_Income": 150000.0
        },
        {
            "Score_Source_2": 0.8,
            "Score_Source_3": 0.7,
            "Credit_Amount": 100000.0,
            "Employed_Years": 10.0,
            "Employed_Days": -3650,
            "Loan_Annuity": 8000.0,
            "Phone_Change": 0,
            "Age_Years": 45.0,
            "Age_Days": 16425,
            "Registration_Days": -1000,
            "Registration_Years": 2.7,
            "ID_Days": -5000,
            "ID_Years": 13.7,
            "Population_Region_Relative": 0.05,
            "Client_Income": 250000.0
        },
        {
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
    ]
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict/batch",
            headers={"Content-Type": "application/json"},
            json=batch_data
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Batch Size: {result['batch_size']}")
            print("Predictions:")
            for pred in result['predictions']:
                print(f"  Application {pred['index']}: {pred['prediction']} ({'Default' if pred['prediction'] == 1 else 'No Default'}) - {pred['risk_level']} risk ({pred['probability']:.4f})")
            return True
        else:
            print(f"Error: {response.text}")
            return False
    except Exception as e:
        print(f"Batch test failed: {e}")
        return False

def test_invalid_data():
    """Test API with invalid data"""
    print("\nTesting with invalid data...")
    
    # Missing required field
    invalid_data = {
        "Score_Source_2": 0.25,
        "Score_Source_3": 0.044,
        # Missing Credit_Amount
        "Employed_Years": 5.5,
        "Employed_Days": -2000
    }
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers={"Content-Type": "application/json"},
            json=invalid_data
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 422:  # Validation error expected
            print("Validation error correctly returned")
            return True
        else:
            print(f"Unexpected response: {response.text}")
            return False
    except Exception as e:
        print(f"Invalid data test failed: {e}")
        return False

def run_performance_test():
    """Run a simple performance test"""
    print("\nRunning performance test...")
    
    test_data = {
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
    
    num_requests = 10
    start_time = time.time()
    success_count = 0
    
    for i in range(num_requests):
        try:
            response = requests.post(
                f"{BASE_URL}/predict",
                headers={"Content-Type": "application/json"},
                json=test_data
            )
            if response.status_code == 200:
                success_count += 1
        except Exception as e:
            print(f"Request {i+1} failed: {e}")
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_requests
    
    print(f"Completed {success_count}/{num_requests} requests")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Average time per request: {avg_time:.3f} seconds")
    print(f"Requests per second: {num_requests/total_time:.2f}")
    
    return success_count == num_requests

def main():
    """Run all tests"""
    print("=" * 60)
    print("Loan Default Prediction API - Comprehensive Test Suite")
    print("=" * 60)
    print(f"Test started at: {datetime.now().isoformat()}")
    
    tests = [
        ("Health Check", test_health_check),
        ("Model Info", test_model_info),
        ("Single Prediction", test_single_prediction),
        ("Batch Prediction", test_batch_prediction),
        ("Invalid Data", test_invalid_data),
        ("Performance Test", run_performance_test)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'-' * 40}")
        try:
            result = test_func()
            results.append((test_name, result))
            status = "PASSED" if result else "FAILED"
            print(f"{test_name}: {status}")
        except Exception as e:
            print(f"{test_name}: FAILED - {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'=' * 60}")
    print("TEST SUMMARY")
    print(f"{'=' * 60}")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:<20}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    print(f"Success rate: {(passed/total)*100:.1f}%")
    print(f"Test completed at: {datetime.now().isoformat()}")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)