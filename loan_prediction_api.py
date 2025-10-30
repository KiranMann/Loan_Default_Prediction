#!/usr/bin/env python3
"""
FastAPI application for Loan Default Prediction
Provides REST API endpoints for real-time loan default predictions
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator, Field
import uvicorn
import pandas as pd
import numpy as np
import joblib
import os
import glob
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Loan Default Prediction API",
    description="Real-time loan default prediction using ML model",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Global variables for model and encoders
model = None
label_encoders = {}
feature_columns = []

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
    description="REST API for predicting loan default probability using machine learning",
    version="1.0.0",
    lifespan=lifespan
)

class LoanApplication(BaseModel):
    """Pydantic model for loan application data"""
    
    # Basic client information
    client_income: float = Field(..., gt=0, description="Client Income in $")
    car_owned: int = Field(..., ge=0, le=1, description="Car owned (0=No, 1=Yes)")
    bike_owned: int = Field(..., ge=0, le=1, description="Bike owned (0=No, 1=Yes)")
    active_loan: int = Field(..., ge=0, le=1, description="Active loan (0=No, 1=Yes)")
    house_own: int = Field(..., ge=0, le=1, description="House owned (0=No, 1=Yes)")
    child_count: int = Field(..., ge=0, le=10, description="Number of children")
    
    # Loan details
    credit_amount: float = Field(..., gt=0, description="Credit amount in $")
    loan_annuity: float = Field(..., gt=0, description="Loan annuity in $")
    loan_contract_type: str = Field(..., description="Loan Type (CL=Cash Loan, RL=Revolving Loan)")
    
    # Client demographics
    client_income_type: str = Field(..., description="Client income type")
    client_education: str = Field(..., description="Education level")
    client_marital_status: str = Field(..., description="Marital status (D=Divorced, S=Single, M=Married, W=Widowed)")
    client_gender: str = Field(..., description="Gender (M/F)")
    client_housing_type: str = Field(..., description="Housing situation")
    
    # Age and employment
    age_days: int = Field(..., gt=0, description="Age in days")
    employed_days: int = Field(..., description="Employment duration in days")
    
    # Additional information
    population_region_relative: float = Field(..., ge=0, le=1, description="Relative population of region")
    registration_days: int = Field(..., description="Days since registration change")
    id_days: int = Field(..., description="Days since ID change")
    own_house_age: float = Field(..., ge=0, description="House age in years")
    
    # Contact information
    mobile_tag: int = Field(..., ge=0, le=1, description="Mobile provided (0=No, 1=Yes)")
    homephone_tag: int = Field(..., ge=0, le=1, description="Home phone provided (0=No, 1=Yes)")
    workphone_working: int = Field(..., ge=0, le=1, description="Work phone reachable (0=No, 1=Yes)")
    
    # Professional information
    client_occupation: str = Field(..., description="Client occupation")
    client_family_members: int = Field(..., ge=1, le=20, description="Number of family members")
    client_city_rating: int = Field(..., ge=1, le=3, description="City rating (1=Average, 2=Good, 3=Best)")
    type_organization: str = Field(..., description="Organization type")
    
    # Application details
    application_process_day: int = Field(..., ge=0, le=6, description="Day of week (0=Sun, 6=Sat)")
    application_process_hour: int = Field(..., ge=0, le=23, description="Hour of application")
    
    # Verification flags
    client_permanent_match_tag: int = Field(..., ge=0, le=1, description="Address match (0=No, 1=Yes)")
    client_contact_work_tag: int = Field(..., ge=0, le=1, description="Work address match (0=No, 1=Yes)")
    
    # Scores and social factors
    score_source_1: float = Field(..., ge=0, le=1, description="Normalized score from source 1")
    score_source_2: float = Field(..., ge=0, le=1, description="Normalized score from source 2")
    score_source_3: float = Field(..., ge=0, le=1, description="Normalized score from source 3")
    social_circle_default: int = Field(..., ge=0, description="Number of defaulted contacts")
    phone_change: int = Field(..., description="Days since phone change")
    credit_bureau: int = Field(..., ge=0, description="Credit bureau inquiries")
    
    # Companion information
    accompany_client: Optional[str] = Field(None, description="Who accompanied client")

    @field_validator('loan_contract_type')
    @classmethod
    def validate_loan_contract_type(cls, v):
        if v not in ['CB', 'CL']:
            raise ValueError('loan_contract_type must be CB or CL')
        return v
    
    @field_validator('client_marital_status')
    @classmethod
    def validate_marital_status(cls, v):
        if v not in ['M', 'S', 'Civil marriage', 'Widow', 'Separated']:
            raise ValueError('client_marital_status must be one of: M, S, Civil marriage, Widow, Separated')
        return v
    
    @field_validator('client_gender')
    @classmethod
    def validate_gender(cls, v):
        if v not in ['M', 'F']:
            raise ValueError('client_gender must be M or F')
        return v

class PredictionResponse(BaseModel):
    """Response model for prediction results"""
    
    prediction: int = Field(..., description="Prediction (0=No Default, 1=Default)")
    probability: float = Field(..., description="Probability of default")
    risk_level: str = Field(..., description="Risk level (Low/Medium/High)")
    confidence: float = Field(..., description="Model confidence")
    timestamp: str = Field(..., description="Prediction timestamp")
    model_version: str = Field(..., description="Model version used")

class BatchPredictionRequest(BaseModel):
    """Model for batch prediction requests"""
    applications: List[LoanApplication] = Field(..., description="List of loan applications")

class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions"""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    summary: Dict[str, Any] = Field(..., description="Batch summary statistics")

def load_model():
    """Load the trained model and encoders"""
    global model, label_encoders, feature_columns
    
    # Try new test model first
    model_path = "api_test_model.pkl"
    if not os.path.exists(model_path):
        # Fallback to artifacts
        model_files = [f for f in os.listdir("artifacts") if f.startswith("loan_default_model_") and f.endswith(".pkl")]
        if not model_files:
            raise FileNotFoundError("No model files found")
        model_path = os.path.join("artifacts", model_files[-1])
    
    logger.info(f"Loading model from: {model_path}")
    
    try:
        # Load model data
        model_data = joblib.load(model_path)
        
        if isinstance(model_data, dict):
            model = model_data['model']
            label_encoders = model_data.get('label_encoders', {})
            feature_columns = model_data.get('feature_columns', [])
        else:
            # Assume it's just the model
            model = model_data
            label_encoders = {}
            feature_columns = []
        
        # Verify model has predict method
        if not hasattr(model, 'predict'):
            raise ValueError(f"Loaded object doesn't have predict method. Type: {type(model)}")
        
        logger.info(f"Model loaded successfully: {{'model_path': '{model_path}', 'model_type': '{type(model).__name__}', 'loaded_at': '{datetime.now().isoformat()}', 'feature_count': {len(feature_columns)}}}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

def preprocess_application(application: LoanApplication) -> pd.DataFrame:
    """Preprocess loan application data for prediction"""
    
    # Convert to dictionary
    app_dict = application.dict()
    
    # Create DataFrame
    df = pd.DataFrame([app_dict])
    
    # Apply feature engineering (simplified version)
    # Note: In production, you should apply the same preprocessing as training
    
    # Calculate derived features
    df['Income_Credit_Ratio'] = df['client_income'] / df['credit_amount']
    df['Annuity_Income_Ratio'] = df['loan_annuity'] / df['client_income']
    df['Age_Years'] = df['age_days'] / 365.25
    df['Employment_Years'] = np.where(df['employed_days'] < 0, 
                                     abs(df['employed_days']) / 365.25, 0)
    
    # Age groups
    df['Age_Group'] = pd.cut(df['Age_Years'], 
                            bins=[0, 25, 35, 45, 55, 100], 
                            labels=['18-25', '26-35', '36-45', '46-55', '55+'])
    
    # Income groups
    df['Income_Group'] = pd.cut(df['client_income'], 
                               bins=[0, 50000, 100000, 200000, float('inf')],
                               labels=['Low', 'Medium', 'High', 'Very High'])
    
    # Handle categorical variables (basic encoding)
    categorical_columns = ['loan_contract_type', 'client_income_type', 'client_education',
                          'client_marital_status', 'client_gender', 'client_housing_type',
                          'client_occupation', 'type_organization', 'Age_Group', 'Income_Group']
    
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].astype('category')
    
    # One-hot encoding for categorical variables
    df_encoded = pd.get_dummies(df, columns=categorical_columns, drop_first=True)
    
    # Ensure all required features are present
    if feature_columns:
        for col in feature_columns:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        
        # Select only the features used in training
        df_encoded = df_encoded[feature_columns]
    
    return df_encoded

def calculate_risk_level(probability: float) -> str:
    """Calculate risk level based on probability"""
    if probability < 0.3:
        return "Low"
    elif probability < 0.7:
        return "Medium"
    else:
        return "High"


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Loan Default Prediction API",
        "status": "healthy",
        "version": "2.0.0",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_metadata": model_metadata,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/model-info")
async def get_model_info():
    """Get model information and metadata"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_metadata": model_metadata,
        "feature_count": len(feature_columns) if feature_columns else "unknown",
        "model_type": type(model).__name__,
        "available_endpoints": [
            "/predict - Single prediction",
            "/predict/batch - Batch predictions",
            "/model-info - Model information"
        ]
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_default(application: LoanApplication):
    """Predict loan default for a single application"""
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Preprocess the application
        processed_data = preprocess_application(application)
        
        # Make prediction
        prediction = model.predict(processed_data)[0]
        probability = model.predict_proba(processed_data)[0][1]  # Probability of default
        
        # Calculate additional metrics
        risk_level = calculate_risk_level(probability)
        confidence = max(model.predict_proba(processed_data)[0])
        
        response = PredictionResponse(
            prediction=int(prediction),
            probability=round(probability, 4),
            risk_level=risk_level,
            confidence=round(confidence, 4),
            timestamp=datetime.now().isoformat(),
            model_version=model_metadata.get("model_path", "unknown")
        )
        
        logger.info(f"Prediction made: {prediction}, Probability: {probability:.4f}")
        return response
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Predict loan defaults for multiple applications"""
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(request.applications) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 applications per batch")
    
    try:
        predictions = []
        probabilities = []
        
        for application in request.applications:
            # Preprocess each application
            processed_data = preprocess_application(application)
            
            # Make prediction
            prediction = model.predict(processed_data)[0]
            probability = model.predict_proba(processed_data)[0][1]
            
            # Calculate metrics
            risk_level = calculate_risk_level(probability)
            confidence = max(model.predict_proba(processed_data)[0])
            
            pred_response = PredictionResponse(
                prediction=int(prediction),
                probability=round(probability, 4),
                risk_level=risk_level,
                confidence=round(confidence, 4),
                timestamp=datetime.now().isoformat(),
                model_version=model_metadata.get("model_path", "unknown")
            )
            
            predictions.append(pred_response)
            probabilities.append(probability)
        
        # Calculate summary statistics
        summary = {
            "total_applications": len(request.applications),
            "predicted_defaults": sum(1 for p in predictions if p.prediction == 1),
            "average_default_probability": round(np.mean(probabilities), 4),
            "high_risk_count": sum(1 for p in predictions if p.risk_level == "High"),
            "medium_risk_count": sum(1 for p in predictions if p.risk_level == "Medium"),
            "low_risk_count": sum(1 for p in predictions if p.risk_level == "Low")
        }
        
        response = BatchPredictionResponse(
            predictions=predictions,
            summary=summary
        )
        
        logger.info(f"Batch prediction completed: {len(predictions)} applications processed")
        return response
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/predict/example")
async def get_example_request():
    """Get an example loan application for testing"""
    example = {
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
    }
    
    return {
        "message": "Example loan application data",
        "example_request": example,
        "usage": "POST this data to /predict endpoint"
    }

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=True)