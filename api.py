"""
FastAPI backend for Ride-Hailing ML Prediction System.
Provides REST API endpoints for cancellation and demand prediction.
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import logging
import asyncio
import os
from datetime import datetime
import traceback

# Import our ML components
from inference import RideHailingPredictor, create_sample_input, create_sample_demand_input

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Ride-Hailing ML Prediction API",
    description="Production-ready API for predicting ride cancellations and demand forecasting",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance
predictor = None

# Pydantic models for request/response validation
class RideRequest(BaseModel):
    """Request model for ride cancellation prediction."""
    date: str = Field(..., example="2024-01-15", description="Date in YYYY-MM-DD format")
    time: str = Field(..., example="08:30:00", description="Time in HH:MM:SS format")
    vehicle_type: str = Field(..., example="Car", description="Vehicle type: Car, Auto, Bike")
    pickup_location: str = Field(..., example="CP", description="Pickup location code")
    drop_location: str = Field(..., example="Connaught Place", description="Drop location name")
    booking_value: float = Field(..., example=250.0, description="Booking value in currency units")
    ride_distance: float = Field(..., example=8.5, description="Ride distance in kilometers")
    driver_ratings: float = Field(..., example=4.2, description="Driver rating (1-5)")
    customer_rating: float = Field(..., example=4.5, description="Customer rating (1-5)")
    payment_method: str = Field(..., example="Digital", description="Payment method")
    avg_vtat: float = Field(..., example=12.0, description="Average Vehicle Time to Arrive (minutes)")
    avg_ctat: float = Field(..., example=15.0, description="Average Customer Time to Arrive (minutes)")
    cancelled_rides_by_customer: int = Field(..., example=2, description="Number of rides cancelled by customer")
    cancelled_rides_by_driver: int = Field(..., example=1, description="Number of rides cancelled by driver")
    
    class Config:
        json_schema_extra = {
            "example": {
                "date": "2024-01-15",
                "time": "08:30:00",
                "vehicle_type": "Car",
                "pickup_location": "CP",
                "drop_location": "Connaught Place",
                "booking_value": 250.0,
                "ride_distance": 8.5,
                "driver_ratings": 4.2,
                "customer_rating": 4.5,
                "payment_method": "Digital",
                "avg_vtat": 12.0,
                "avg_ctat": 15.0,
                "cancelled_rides_by_customer": 2,
                "cancelled_rides_by_driver": 1
            }
        }

class DemandRequest(BaseModel):
    """Request model for demand prediction."""
    pickup_location: str = Field(..., example="CP", description="Pickup location code")
    hour: int = Field(..., example=8, description="Hour of day (0-23)")
    day_of_week: int = Field(..., example=1, description="Day of week (0=Monday, 6=Sunday)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "pickup_location": "CP",
                "hour": 8,
                "day_of_week": 1
            }
        }

class CancellationResponse(BaseModel):
    """Response model for cancellation prediction."""
    cancellation_probability: float = Field(..., description="Probability of cancellation (0-1)")
    risk_level: str = Field(..., description="Risk level: Low, Medium, High")
    binary_prediction: str = Field(..., description="Will Complete or Will Cancel")
    key_factors: Dict[str, str] = Field(..., description="Key factors influencing prediction")

class DemandResponse(BaseModel):
    """Response model for demand prediction."""
    predicted_demand: float = Field(..., description="Predicted demand value")
    demand_level: str = Field(..., description="Demand level: Low, Medium, High")

class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    timestamp: str
    models_loaded: bool
    version: str

class BatchRideRequest(BaseModel):
    """Request model for batch predictions."""
    rides: List[RideRequest]

class BatchCancellationResponse(BaseModel):
    """Response model for batch cancellation predictions."""
    predictions: List[CancellationResponse]
    total_processed: int

# Dependency to get predictor instance
async def get_predictor():
    """Dependency to get the predictor instance."""
    global predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="ML models not loaded")
    return predictor

# Startup event to load models
@app.on_event("startup")
async def startup_event():
    """Load ML models on startup."""
    global predictor
    try:
        logger.info("Loading ML models...")
        predictor = RideHailingPredictor()
        predictor.load_models()
        logger.info("ML models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load ML models: {e}")
        logger.error(traceback.format_exc())
        # Don't exit, let the app start but return errors for predictions

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Ride-Hailing ML Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    global predictor
    return HealthResponse(
        status="healthy" if predictor is not None else "unhealthy",
        timestamp=datetime.now().isoformat(),
        models_loaded=predictor is not None,
        version="1.0.0"
    )

def _convert_ride_request_to_dict(ride: RideRequest) -> Dict:
    """Convert RideRequest to dictionary format expected by ML model."""
    return {
        'Date': ride.date,
        'Time': ride.time,
        'Vehicle Type': ride.vehicle_type,
        'Pickup Location': ride.pickup_location,
        'Drop Location': ride.drop_location,
        'Booking Value': ride.booking_value,
        'Ride Distance': ride.ride_distance,
        'Driver Ratings': ride.driver_ratings,
        'Customer Rating': ride.customer_rating,
        'Payment Method': ride.payment_method,
        'Avg VTAT': ride.avg_vtat,
        'Avg CTAT': ride.avg_ctat,
        'Cancelled Rides by Customer': ride.cancelled_rides_by_customer,
        'Cancelled Rides by Driver': ride.cancelled_rides_by_driver,
    }

def _convert_demand_request_to_dict(demand: DemandRequest) -> Dict:
    """Convert DemandRequest to dictionary format expected by ML model."""
    return {
        'Pickup Location': demand.pickup_location,
        'Hour': demand.hour,
        'Day of Week': demand.day_of_week
    }

def _determine_risk_level(probability: float) -> str:
    """Determine risk level based on cancellation probability."""
    if probability < 0.3:
        return "Low"
    elif probability < 0.7:
        return "Medium"
    else:
        return "High"

def _determine_demand_level(demand: float) -> str:
    """Determine demand level based on predicted demand."""
    if demand < 2.0:
        return "Low"
    elif demand < 5.0:
        return "Medium"
    else:
        return "High"

def _get_key_factors(ride_data: Dict, probability: float) -> Dict[str, str]:
    """Identify key factors influencing the prediction."""
    factors = {}
    
    # VTAT is the most important factor based on our model analysis
    vtat = ride_data.get('Avg VTAT', 0)
    if vtat >= 35:
        factors['wait_time'] = f"Critical: {vtat} min wait time exceeds 35min threshold"
    elif vtat >= 30:
        factors['wait_time'] = f"Caution: {vtat} min wait time approaching threshold"
    else:
        factors['wait_time'] = f"Safe: {vtat} min wait time below threshold"
    
    # Distance factor
    distance = ride_data.get('Ride Distance', 0)
    if distance > 20:
        factors['distance'] = f"Long ride: {distance} km"
    elif distance < 5:
        factors['distance'] = f"Short ride: {distance} km"
    
    # Rating factors
    driver_rating = ride_data.get('Driver Ratings', 5)
    if driver_rating < 3:
        factors['driver_rating'] = f"Low driver rating: {driver_rating}/5"
    
    # Cancellation history
    customer_cancels = ride_data.get('Cancelled Rides by Customer', 0)
    if customer_cancels > 3:
        factors['customer_history'] = f"High cancellation history: {customer_cancels} cancellations"
    
    return factors

@app.post("/predict/cancellation", response_model=CancellationResponse)
async def predict_cancellation(
    ride: RideRequest,
    predictor: RideHailingPredictor = Depends(get_predictor)
):
    """Predict the probability of ride cancellation."""
    try:
        # Convert request to dictionary format
        ride_data = _convert_ride_request_to_dict(ride)
        
        # Make prediction
        probability = predictor.predict_cancellation(ride_data, return_probability=True)
        binary_pred = predictor.predict_cancellation(ride_data, return_probability=False)
        
        # Determine risk level and key factors
        risk_level = _determine_risk_level(probability)
        key_factors = _get_key_factors(ride_data, probability)
        
        return CancellationResponse(
            cancellation_probability=probability,
            risk_level=risk_level,
            binary_prediction="Will Cancel" if binary_pred else "Will Complete",
            key_factors=key_factors
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/demand", response_model=DemandResponse)
async def predict_demand(
    demand: DemandRequest,
    predictor: RideHailingPredictor = Depends(get_predictor)
):
    """Predict ride demand for a location and time."""
    try:
        # Convert request to dictionary format
        demand_data = _convert_demand_request_to_dict(demand)
        
        # Make prediction
        predicted_demand = predictor.predict_demand(demand_data)
        
        # Determine demand level
        demand_level = _determine_demand_level(predicted_demand)
        
        return DemandResponse(
            predicted_demand=predicted_demand,
            demand_level=demand_level
        )
        
    except Exception as e:
        logger.error(f"Demand prediction error: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Demand prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchCancellationResponse)
async def predict_batch_cancellation(
    batch_request: BatchRideRequest,
    predictor: RideHailingPredictor = Depends(get_predictor)
):
    """Predict cancellation probability for multiple rides."""
    try:
        predictions = []
        
        for ride in batch_request.rides:
            # Convert and predict for each ride
            ride_data = _convert_ride_request_to_dict(ride)
            probability = predictor.predict_cancellation(ride_data, return_probability=True)
            binary_pred = predictor.predict_cancellation(ride_data, return_probability=False)
            
            risk_level = _determine_risk_level(probability)
            key_factors = _get_key_factors(ride_data, probability)
            
            predictions.append(CancellationResponse(
                cancellation_probability=probability,
                risk_level=risk_level,
                binary_prediction="Will Cancel" if binary_pred else "Will Complete",
                key_factors=key_factors
            ))
        
        return BatchCancellationResponse(
            predictions=predictions,
            total_processed=len(predictions)
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/examples/ride", response_model=Dict)
async def get_example_ride():
    """Get an example ride data for testing."""
    return create_sample_input()

@app.get("/examples/demand", response_model=Dict)
async def get_example_demand():
    """Get an example demand data for testing."""
    return create_sample_demand_input()

# Demonstrate the 35-minute threshold
@app.get("/demo/threshold", response_model=List[CancellationResponse])
async def demonstrate_threshold(predictor: RideHailingPredictor = Depends(get_predictor)):
    """Demonstrate the critical 35-minute threshold discovery."""
    try:
        base_ride = create_sample_input()
        scenarios = [
            {"name": "Safe Zone", "vtat": 30.0},
            {"name": "Critical Threshold", "vtat": 35.0},
            {"name": "High Risk", "vtat": 40.0}
        ]
        
        results = []
        for scenario in scenarios:
            ride_data = {**base_ride, 'Avg VTAT': scenario['vtat']}
            probability = predictor.predict_cancellation(ride_data, return_probability=True)
            binary_pred = predictor.predict_cancellation(ride_data, return_probability=False)
            
            risk_level = _determine_risk_level(probability)
            key_factors = _get_key_factors(ride_data, probability)
            key_factors['scenario'] = scenario['name']
            
            results.append(CancellationResponse(
                cancellation_probability=probability,
                risk_level=risk_level,
                binary_prediction="Will Cancel" if binary_pred else "Will Complete",
                key_factors=key_factors
            ))
        
        return results
        
    except Exception as e:
        logger.error(f"Threshold demo error: {e}")
        raise HTTPException(status_code=500, detail=f"Threshold demonstration failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)