#!/bin/bash

# Loan Default Prediction API Startup Script
# This script starts the FastAPI server for loan default predictions

echo "=========================================="
echo "Loan Default Prediction API"
echo "=========================================="

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "❌ Python is not installed. Please install Python 3.8+ first."
    exit 1
fi

# Check if required packages are installed
echo "🔍 Checking dependencies..."
python -c "import fastapi, uvicorn, pandas, sklearn, joblib" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Missing dependencies. Installing required packages..."
    pip install fastapi uvicorn pandas scikit-learn joblib
    if [ $? -ne 0 ]; then
        echo "❌ Failed to install dependencies. Please install manually:"
        echo "   pip install fastapi uvicorn pandas scikit-learn joblib"
        exit 1
    fi
fi

# Check if model file exists
if [ ! -f "api_test_model.pkl" ]; then
    echo "❌ Model file 'api_test_model.pkl' not found."
    echo "   Please ensure the model file is in the current directory."
    exit 1
fi

# Check if port 8000 is available
if lsof -Pi :8000 -sTCP:LISTEN -t >/dev/null ; then
    echo "⚠️  Port 8000 is already in use. Attempting to stop existing processes..."
    pkill -f "uvicorn.*simple_api"
    sleep 2
    if lsof -Pi :8000 -sTCP:LISTEN -t >/dev/null ; then
        echo "❌ Could not free port 8000. Please manually stop the process using port 8000."
        echo "   You can use: pkill -f uvicorn"
        exit 1
    fi
fi

echo "✅ All checks passed!"
echo ""
echo "🚀 Starting Loan Default Prediction API..."
echo "   Server will be available at: http://localhost:8000"
echo "   API Documentation: http://localhost:8000/docs"
echo "   Health Check: http://localhost:8000/"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start the API server
uvicorn simple_api:app --host 0.0.0.0 --port 8000 --reload

echo ""
echo "🛑 API server stopped"