# Loan Default Prediction API

A production-ready FastAPI application for predicting loan default probability using machine learning.

## 🚀 Features

- **Real-time Predictions**: Single loan application predictions
- **Batch Processing**: Process multiple applications simultaneously  
- **Risk Assessment**: Automatic risk level classification (Low/Medium/High)
- **Model Information**: API endpoints for model metadata
- **Health Monitoring**: Built-in health checks and status monitoring
- **High Performance**: Sub-10ms prediction response times
- **Input Validation**: Comprehensive data validation with detailed error messages

## 📊 Model Performance

- **Algorithm**: Gradient Boosting Classifier
- **Accuracy**: 91.44% on test data
- **Features**: 15 engineered features from loan application data
- **Response Time**: ~5ms average per prediction

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- pip package manager

### Quick Start

1. **Install Dependencies**
   ```bash
   pip install fastapi uvicorn pandas scikit-learn joblib
   ```

2. **Start the API Server**
   ```bash
   # Option 1: Direct Python execution
   python simple_api.py
   
   # Option 2: Using uvicorn (recommended for production)
   uvicorn simple_api:app --host 0.0.0.0 --port 8000
   
   # Option 3: Background execution
   nohup uvicorn simple_api:app --host 0.0.0.0 --port 8000 > api.log 2>&1 &
   ```

3. **Verify Installation**
   ```bash
   curl http://localhost:8000/
   ```

## 📝 API Documentation

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Health Check
```http
GET /
```
**Response:**
```json
{
  "message": "Loan Default Prediction API",
  "status": "healthy",
  "version": "1.0.0",
  "model_loaded": true,
  "timestamp": "2025-10-31T10:12:27.255818"
}
```

#### 2. Single Prediction
```http
POST /predict
```
**Request Body:**
```json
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
}
```

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.7790361853385237,
  "risk_level": "High",
  "confidence": 0.7790361853385237,
  "timestamp": "2025-10-31T10:11:03.145963"
}
```

#### 3. Batch Prediction
```http
POST /predict/batch
```
**Request Body:**
```json
[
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
  }
]
```

**Response:**
```json
{
  "predictions": [
    {
      "index": 0,
      "prediction": 1,
      "probability": 0.7790361853385237,
      "risk_level": "High",
      "confidence": 0.7790361853385237
    }
  ],
  "batch_size": 1,
  "timestamp": "2025-10-31T10:11:40.826220"
}
```

#### 4. Model Information
```http
GET /model/info
```
**Response:**
```json
{
  "model_type": "GradientBoostingClassifier",
  "feature_count": 15,
  "features": [
    "Score_Source_2", "Score_Source_3", "Credit_Amount",
    "Employed_Years", "Employed_Days", "Loan_Annuity",
    "Phone_Change", "Age_Years", "Age_Days",
    "Registration_Days", "Registration_Years", "ID_Days",
    "ID_Years", "Population_Region_Relative", "Client_Income"
  ],
  "timestamp": "2025-10-31T10:11:07.983781"
}
```

## 📋 Input Fields

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `Score_Source_2` | float | Credit score from source 2 | 0.25 |
| `Score_Source_3` | float | Credit score from source 3 | 0.044 |
| `Credit_Amount` | float | Requested loan amount | 500000.0 |
| `Employed_Years` | float | Years of employment | 5.5 |
| `Employed_Days` | float | Days employed (negative = active) | -2000 |
| `Loan_Annuity` | float | Annual loan payment | 25000.0 |
| `Phone_Change` | int | Number of phone changes | 0 |
| `Age_Years` | float | Age in years | 32.9 |
| `Age_Days` | float | Age in days | 12000 |
| `Registration_Days` | float | Days since registration | 0 |
| `Registration_Years` | float | Years since registration | 0.0 |
| `ID_Days` | float | Days since ID issue | -3000 |
| `ID_Years` | float | Years since ID issue | 8.2 |
| `Population_Region_Relative` | float | Population density metric | 0.035 |
| `Client_Income` | float | Annual income | 150000.0 |

## 🎯 Output Interpretation

### Prediction Values
- **0**: No Default (loan likely to be repaid)
- **1**: Default (high risk of non-payment)

### Risk Levels
- **Low**: Probability < 0.3 (Safe to approve)
- **Medium**: Probability 0.3-0.7 (Requires review)
- **High**: Probability > 0.7 (High risk, careful consideration needed)

### Confidence
- Range: 0.0 to 1.0
- Higher values indicate greater model certainty

## 🧪 Testing

### Run Comprehensive Tests
```bash
python comprehensive_test.py
```

### Manual Testing Examples

**High Risk Application:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d @simple_test.json
```

**Low Risk Application:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d @low_risk_test.json
```

**Batch Processing:**
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d @batch_test.json
```

## 🚀 Production Deployment

### Docker Deployment
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "simple_api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Environment Variables
```bash
export API_HOST=0.0.0.0
export API_PORT=8000
export MODEL_PATH=api_test_model.pkl
```

### Production Server
```bash
# With Gunicorn for production
pip install gunicorn
gunicorn simple_api:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## 📊 Performance Metrics

- **Throughput**: ~200 requests/second
- **Latency**: 5ms average response time
- **Memory Usage**: ~100MB baseline
- **Batch Limit**: 100 applications per request

## 🔧 Troubleshooting

### Common Issues

1. **Model Not Found**
   ```
   Error: No model files found
   ```
   **Solution**: Ensure `api_test_model.pkl` exists in the project directory

2. **Port Already in Use**
   ```
   Error: [Errno 48] Address already in use
   ```
   **Solution**: Use a different port or kill existing processes
   ```bash
   pkill -f uvicorn
   ```

3. **Import Errors**
   ```
   ModuleNotFoundError: No module named 'fastapi'
   ```
   **Solution**: Install required packages
   ```bash
   pip install fastapi uvicorn pandas scikit-learn joblib
   ```

### Health Check
Always verify the API is running:
```bash
curl http://localhost:8000/
```

## 📈 Monitoring & Logging

### Access Logs
```bash
# View real-time logs
tail -f api.log

# View simple API logs  
tail -f simple_api.log
```

### Performance Monitoring
The API includes built-in performance metrics accessible via the test suite.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run the test suite
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 📞 Support

For issues or questions:
- Check the troubleshooting section
- Run the comprehensive test suite
- Review the API logs for detailed error messages

---

**Built with ❤️ using FastAPI and scikit-learn**