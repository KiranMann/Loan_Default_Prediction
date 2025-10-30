#!/usr/bin/env python3
"""
Simple FastAPI application for Loan Default Prediction
Provides REST API endpoints for real-time loan default predictions
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
import pandas as pd
import numpy as np
import joblib
import os
import logging
from datetime import datetime
from typing import List, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model
model = None
feature_columns = []

class LoanData(BaseModel):
    """Simplified input model for loan default prediction"""
    Score_Source_2: float
    Score_Source_3: float
    Credit_Amount: float
    Employed_Years: float
    Employed_Days: float
    Loan_Annuity: float
    Phone_Change: int
    Age_Years: float
    Age_Days: float
    Registration_Days: float
    Registration_Years: float
    ID_Days: float
    ID_Years: float
    Population_Region_Relative: float
    Client_Income: float

class PredictionResponse(BaseModel):
    """Response model for prediction results"""
    prediction: int
    probability: float
    risk_level: str
    confidence: float
    timestamp: str

def load_model():
    """Load the trained model"""
    global model, feature_columns
    
    model_path = "api_test_model.pkl"
    logger.info(f"Loading model from: {model_path}")
    
    try:
        model_data = joblib.load(model_path)
        
        if isinstance(model_data, dict):
            model = model_data['model']
            feature_columns = model_data.get('feature_columns', [])
        else:
            model = model_data
            feature_columns = []
        
        logger.info(f"Model loaded successfully. Type: {type(model).__name__}, Features: {len(feature_columns)}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

def calculate_risk_level(probability: float) -> str:
    """Calculate risk level based on probability"""
    if probability < 0.3:
        return "Low"
    elif probability < 0.7:
        return "Medium"
    else:
        return "High"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown"""
    # Startup
    try:
        load_model()
        logger.info("API startup completed successfully")
        yield
    except Exception as e:
        logger.error(f"Failed to start API: {e}")
        raise
    # Shutdown
    logger.info("API shutdown")

# Create FastAPI app with lifespan
app = FastAPI(
    title="Loan Default Prediction API",
    description="Simple REST API for predicting loan default probability",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Loan Default Prediction API",
        "status": "healthy",
        "version": "1.0.0",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_default(loan_data: LoanData):
    """
    Predict loan default probability for a single application
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([loan_data.dict()])
        
        # Make prediction
        prediction_proba = model.predict_proba(df)[0]
        prediction = int(model.predict(df)[0])
        probability = float(prediction_proba[1])  # Probability of default (class 1)
        
        # Calculate risk level and confidence
        risk_level = calculate_risk_level(probability)
        confidence = float(max(prediction_proba))
        
        return PredictionResponse(
            prediction=prediction,
            probability=probability,
            risk_level=risk_level,
            confidence=confidence,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(loan_applications: List[LoanData]):
    """
    Predict loan default probability for multiple applications
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    if len(loan_applications) > 100:
        raise HTTPException(status_code=400, detail="Batch size cannot exceed 100 applications")
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([app.dict() for app in loan_applications])
        
        # Make predictions
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            probability = float(prob[1])  # Probability of default
            results.append({
                "index": i,
                "prediction": int(pred),
                "probability": probability,
                "risk_level": calculate_risk_level(probability),
                "confidence": float(max(prob))
            })
        
        return {
            "predictions": results,
            "batch_size": len(loan_applications),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "timestamp": datetime.now().isoformat()
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)