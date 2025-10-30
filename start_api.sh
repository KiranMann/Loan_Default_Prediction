#!/bin/bash

# Loan Default Prediction API Startup Script

echo "Starting Loan Default Prediction API..."
echo "======================================"

# Check if model exists
if [ ! -f "artifacts/loan_default_model_"*".pkl" ]; then
    echo "ERROR: No trained model found in artifacts directory"
    echo "Please run the training pipeline first:"
    echo "python LoanDefaultPrediction_pipeline.py"
    exit 1
fi

# Check if required packages are installed
echo "Checking dependencies..."
python -c "import fastapi, uvicorn, pydantic, joblib, pandas, numpy, sklearn" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "ERROR: Missing required packages. Installing..."
    pip install fastapi uvicorn pydantic joblib pandas numpy scikit-learn requests
fi

echo "Starting FastAPI server..."
echo "API will be available at:"
echo "- Main API: http://localhost:8001"
echo "- Documentation: http://localhost:8001/docs"
echo "- ReDoc: http://localhost:8001/redoc"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start the API server
python loan_prediction_api.py