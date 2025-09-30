# 📚 API Documentation - RideCast ML System

Complete API reference for the RideCast machine learning prediction system.

## 🌐 Base URL

- **Local Development**: `http://localhost:8000`
- **Production**: `https://your-api-domain.com`

## 🔍 Interactive Documentation

When the API is running, visit these endpoints for interactive documentation:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## 🔧 Common Headers

All POST requests require:

```http
Content-Type: application/json
```

## 📋 Endpoints

### 1. Health & Status

#### `GET /health`

Check API health and model status.

**Response:**

```json
{
  "status": "healthy",
  "timestamp": "2025-09-30T05:25:43.156177",
  "models_loaded": true,
  "version": "1.0.0"
}
```

#### `GET /`

Basic API information.

**Response:**

```json
{
  "message": "Ride-Hailing ML Prediction API",
  "version": "1.0.0",
  "docs": "/docs"
}
```

### 2. Prediction Endpoints

#### `POST /predict/cancellation`

Predict ride cancellation probability.

**Request Body:**

```json
{
  "date": "2024-08-15",
  "time": "14:30:00",
  "vehicle_type": "Sedan",
  "pickup_location": "Manhattan",
  "drop_location": "Brooklyn",
  "booking_value": 25.5,
  "ride_distance": 5.2,
  "driver_ratings": 4.5,
  "customer_rating": 4.2,
  "payment_method": "credit_card",
  "avg_vtat": 5.5,
  "avg_ctat": 3.2,
  "cancelled_rides_by_customer": 2,
  "cancelled_rides_by_driver": 1
}
```

**Response:**

```json
{
  "cancellation_probability": 0.502,
  "risk_level": "Medium",
  "binary_prediction": "Will Cancel",
  "key_factors": {
    "wait_time": "Safe: 5.5 min wait time below threshold"
  }
}
```

**Field Descriptions:**

| Field                         | Type   | Description                       | Example               |
| ----------------------------- | ------ | --------------------------------- | --------------------- |
| `date`                        | string | Ride date (YYYY-MM-DD)            | "2024-08-15"          |
| `time`                        | string | Ride time (HH:MM:SS)              | "14:30:00"            |
| `vehicle_type`                | string | Vehicle type                      | "Car", "Auto", "Bike" |
| `pickup_location`             | string | Pickup location                   | "Manhattan"           |
| `drop_location`               | string | Drop location                     | "Brooklyn"            |
| `booking_value`               | float  | Total booking cost                | 25.50                 |
| `ride_distance`               | float  | Distance in km                    | 5.2                   |
| `driver_ratings`              | float  | Driver rating (1-5)               | 4.5                   |
| `customer_rating`             | float  | Customer rating (1-5)             | 4.2                   |
| `payment_method`              | string | Payment method                    | "credit_card", "cash" |
| `avg_vtat`                    | float  | Avg vehicle time to arrive (min)  | 5.5                   |
| `avg_ctat`                    | float  | Avg customer time to arrive (min) | 3.2                   |
| `cancelled_rides_by_customer` | int    | Past customer cancellations       | 2                     |
| `cancelled_rides_by_driver`   | int    | Past driver cancellations         | 1                     |

#### `POST /predict/demand`

Predict ride demand for location and time.

**Request Body:**

```json
{
  "pickup_location": "Manhattan",
  "hour": 14,
  "day_of_week": 2
}
```

**Response:**

```json
{
  "predicted_demand": 248.0,
  "demand_level": "High"
}
```

**Field Descriptions:**

| Field             | Type   | Description              | Example           |
| ----------------- | ------ | ------------------------ | ----------------- |
| `pickup_location` | string | Location code            | "CP", "Manhattan" |
| `hour`            | int    | Hour of day (0-23)       | 14                |
| `day_of_week`     | int    | Day (0=Monday, 6=Sunday) | 2                 |

#### `POST /predict/batch`

Process multiple cancellation predictions.

**Request Body:**

```json
{
  "rides": [
    {
      "date": "2024-08-15",
      "time": "14:30:00"
      // ... other ride fields
    },
    {
      "date": "2024-08-15",
      "time": "15:00:00"
      // ... other ride fields
    }
  ]
}
```

**Response:**

```json
{
  "predictions": [
    {
      "cancellation_probability": 0.123,
      "risk_level": "Low",
      "binary_prediction": "Will Complete"
    },
    {
      "cancellation_probability": 0.876,
      "risk_level": "High",
      "binary_prediction": "Will Cancel"
    }
  ],
  "summary": {
    "total_rides": 2,
    "high_risk_count": 1,
    "average_risk": 0.4995
  }
}
```

### 3. Example & Demo Endpoints

#### `GET /examples/ride`

Get sample ride data for testing.

**Response:**

```json
{
  "date": "2024-01-15",
  "time": "08:30:00",
  "vehicle_type": "Car"
  // ... complete sample data
}
```

#### `GET /examples/demand`

Get sample demand data for testing.

**Response:**

```json
{
  "pickup_location": "CP",
  "hour": 8,
  "day_of_week": 1
}
```

#### `GET /demo/threshold`

Demonstrate the 35-minute wait time threshold discovery.

**Response:**

```json
[
  {
    "scenario": "Quick pickup (15 min)",
    "cancellation_probability": 0.001,
    "risk_level": "Low"
  },
  {
    "scenario": "Critical threshold (35 min)",
    "cancellation_probability": 0.994,
    "risk_level": "Critical"
  },
  {
    "scenario": "Long wait (45 min)",
    "cancellation_probability": 0.999,
    "risk_level": "Critical"
  }
]
```

## 🚨 Error Responses

### Standard Error Format

```json
{
  "detail": "Error description",
  "error_code": "VALIDATION_ERROR",
  "timestamp": "2025-09-30T05:25:43.156177"
}
```

### Common Error Codes

| Code                 | Status | Description           |
| -------------------- | ------ | --------------------- |
| `VALIDATION_ERROR`   | 422    | Invalid request data  |
| `MODEL_NOT_LOADED`   | 503    | ML models unavailable |
| `INTERNAL_ERROR`     | 500    | Server error          |
| `NOT_FOUND`          | 404    | Endpoint not found    |
| `METHOD_NOT_ALLOWED` | 405    | Wrong HTTP method     |

### Example Validation Error

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "date"],
      "msg": "Field required",
      "input": {...}
    }
  ]
}
```

## 🔄 Response Formats

### Risk Levels

- **Low**: 0.0 - 0.3 probability
- **Medium**: 0.3 - 0.7 probability
- **High**: 0.7 - 0.9 probability
- **Critical**: 0.9 - 1.0 probability

### Demand Levels

- **Low**: < 100 rides
- **Medium**: 100 - 200 rides
- **High**: > 200 rides

## 🧠 Demo Mode Behavior

When ML models aren't available, the API runs in **demo mode**:

- ✅ All endpoints remain functional
- 🎲 Generates realistic predictions based on input patterns
- 📊 Maintains business logic (35-minute threshold)
- 🔄 Consistent response format
- ⚡ Fast response times

**Demo mode indicators:**

- Health endpoint shows `models_loaded: true` (demo models)
- Logs show "Using demo mode prediction"
- Predictions are randomized but realistic

## 🔧 Integration Examples

### Python

```python
import requests

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# Cancellation prediction
ride_data = {
    "date": "2024-08-15",
    "time": "14:30:00",
    # ... other fields
}
response = requests.post(
    "http://localhost:8000/predict/cancellation",
    json=ride_data
)
prediction = response.json()
print(f"Risk: {prediction['risk_level']}")
```

### JavaScript

```javascript
// Fetch prediction
const response = await fetch("http://localhost:8000/predict/cancellation", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    date: "2024-08-15",
    time: "14:30:00",
    // ... other fields
  }),
});

const prediction = await response.json();
console.log(`Cancellation probability: ${prediction.cancellation_probability}`);
```

### curl

```bash
# Quick health check
curl http://localhost:8000/health

# Cancellation prediction
curl -X POST "http://localhost:8000/predict/cancellation" \
     -H "Content-Type: application/json" \
     -d '{"date": "2024-08-15", "time": "14:30:00", ...}'

# Get sample data
curl http://localhost:8000/examples/ride
```

## 📈 Rate Limits

Currently no rate limits are enforced. For production deployment, consider implementing:

- **Per IP**: 100 requests/minute
- **Per endpoint**: Vary based on computational cost
- **Batch endpoint**: Lower limits due to higher resource usage

## 🔐 Authentication

Currently the API is open. For production, consider adding:

- **API Keys**: Simple token-based authentication
- **OAuth2**: For user-based access
- **JWT**: For stateless authentication

## 📊 Monitoring

### Key Metrics to Monitor

- **Response time**: Should be < 100ms for single predictions
- **Error rate**: Should be < 1%
- **Health check**: Should always return 200
- **Demo mode usage**: Track when falling back to demo predictions

### Health Check Details

The `/health` endpoint provides:

- **API status**: Always "healthy" if responding
- **Model status**: `true` if models loaded (including demo mode)
- **Version**: Current API version
- **Timestamp**: Current server time

---

This API documentation ensures developers can easily integrate with the RideCast ML prediction system.
