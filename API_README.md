# Loan Default Prediction API

A FastAPI-based REST API for real-time loan default predictions using a trained machine learning model.

## Features

- **Real-time Predictions**: Get instant loan default predictions
- **Batch Processing**: Process multiple loan applications at once
- **Risk Assessment**: Categorizes applications into Low/Medium/High risk
- **Model Metadata**: Access to model information and performance metrics
- **Input Validation**: Comprehensive validation of loan application data
- **Interactive Documentation**: Auto-generated API documentation

## Quick Start

### 1. Install Dependencies
```bash
pip install fastapi uvicorn pydantic joblib pandas numpy scikit-learn requests
```

### 2. Start the API Server
```bash
# Using the start script
./start_api.sh

# Or manually
python loan_prediction_api.py
```

### 3. Access the API
- **Main API**: http://localhost:8001
- **Interactive Documentation**: http://localhost:8001/docs
- **ReDoc Documentation**: http://localhost:8001/redoc

## API Endpoints

### Health Check
```bash
GET /health
```
Returns API health status and model information.

### Single Prediction
```bash
POST /predict
```
Predict loan default for a single application.

**Example Request:**
```json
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
}
```

**Example Response:**
```json
{
  "prediction": 0,
  "probability": 0.1234,
  "risk_level": "Low",
  "confidence": 0.8765,
  "timestamp": "2025-10-31T12:00:00.000Z",
  "model_version": "artifacts/loan_default_model_20251030_185459.pkl"
}
```

### Batch Prediction
```bash
POST /predict/batch
```
Process multiple loan applications (max 100 per request).

### Get Example Request
```bash
GET /predict/example
```
Returns example loan application data for testing.

### Model Information
```bash
GET /model-info
```
Returns model metadata and available endpoints.

## Field Descriptions

| Field | Type | Description | Valid Values |
|-------|------|-------------|--------------|
| client_income | float | Client income in $ | > 0 |
| car_owned | int | Car owned | 0 (No), 1 (Yes) |
| bike_owned | int | Bike owned | 0 (No), 1 (Yes) |
| active_loan | int | Has active loan | 0 (No), 1 (Yes) |
| house_own | int | Owns house | 0 (No), 1 (Yes) |
| child_count | int | Number of children | 0-10 |
| credit_amount | float | Credit amount in $ | > 0 |
| loan_annuity | float | Loan annuity in $ | > 0 |
| loan_contract_type | string | Loan type | "CL", "RL" |
| client_income_type | string | Income type | Various |
| client_education | string | Education level | Various |
| client_marital_status | string | Marital status | "D", "S", "M", "W" |
| client_gender | string | Gender | "M", "F" |
| age_days | int | Age in days | > 0 |
| employed_days | int | Employment duration in days | Any integer |

*See the interactive documentation at `/docs` for complete field descriptions.*

## Testing the API

### Using the Test Script
```bash
python test_api.py
```

### Using curl
```bash
# Health check
curl -X GET "http://localhost:8001/health"

# Get example request
curl -X GET "http://localhost:8001/predict/example"

# Make a prediction
curl -X POST "http://localhost:8001/predict" \
  -H "Content-Type: application/json" \
  -d @example_request.json
```

### Using Python requests
```python
import requests

# Health check
response = requests.get("http://localhost:8001/health")
print(response.json())

# Get example data
example_response = requests.get("http://localhost:8001/predict/example")
example_data = example_response.json()["example_request"]

# Make prediction
prediction_response = requests.post(
    "http://localhost:8001/predict", 
    json=example_data
)
print(prediction_response.json())
```

## Response Format

### Single Prediction Response
- `prediction`: 0 (No Default) or 1 (Default)
- `probability`: Probability of default (0.0 to 1.0)
- `risk_level`: "Low", "Medium", or "High"
- `confidence`: Model confidence in prediction
- `timestamp`: Prediction timestamp
- `model_version`: Model version used

### Batch Prediction Response
- `predictions`: Array of individual predictions
- `summary`: Batch statistics including counts by risk level

## Error Handling

The API returns appropriate HTTP status codes:
- `200`: Success
- `400`: Bad Request (invalid input data)
- `422`: Validation Error (incorrect field types/values)
- `500`: Internal Server Error
- `503`: Service Unavailable (model not loaded)

## Performance Notes

- Single predictions: ~10-50ms response time
- Batch predictions: ~100-500ms for 100 applications
- Model loading: ~1-2 seconds on startup
- Memory usage: ~200-500MB depending on model size

## Model Information

The API uses a Gradient Boosting model trained on loan default data with:
- 40+ input features
- ROC AUC: 0.85+
- F1-Score: 0.77+
- Model file: `artifacts/loan_default_model_*.pkl`

## Troubleshooting

### Model Not Found Error
```
ERROR: No trained model found in artifacts directory
```
**Solution**: Run the training pipeline first:
```bash
python LoanDefaultPrediction_pipeline.py
```

### Dependency Issues
```
ModuleNotFoundError: No module named 'fastapi'
```
**Solution**: Install required packages:
```bash
pip install -r requirements.txt
```

### Port Already in Use
```
OSError: [Errno 48] Address already in use
```
**Solution**: Change port or kill existing process:
```bash
# Change port
PORT=8002 python loan_prediction_api.py

# Or kill existing process
lsof -ti:8001 | xargs kill -9
```

## Development

### Running in Development Mode
```bash
uvicorn loan_prediction_api:app --reload --port 8001
```

### Adding New Features
1. Modify the `LoanApplication` model for new fields
2. Update preprocessing logic in `preprocess_application()`
3. Update documentation and examples
4. Test with the test script

### Deployment
For production deployment, consider:
- Using a production ASGI server (Gunicorn + Uvicorn)
- Adding authentication/authorization
- Implementing rate limiting
- Adding monitoring and logging
- Using environment variables for configuration

## License

This project is part of the Loan Default Prediction ML Pipeline.