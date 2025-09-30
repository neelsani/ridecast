#!/bin/bash

# Quick Podman startup script for RideCast
# Uses native Podman commands

echo "🚗 Starting RideCast with Podman"

# Build backend image
echo "Building backend..."
podman build -f Dockerfile.api -t ridecast-backend .

# Build frontend image  
echo "Building frontend..."
podman build -f Dockerfile.frontend -t ridecast-frontend .

# Create network
echo "Creating network..."
podman network create ridecast-net || true

# Start backend
echo "Starting backend..."
podman run -d --name ridecast-backend \
  --network ridecast-net \
  -p 8000:8000 \
  -v ./models:/app/models:ro,Z \
  -v ./preprocessing_pipeline.joblib:/app/preprocessing_pipeline.joblib:ro,Z \
  -v ./demand_preprocessing_pipeline.joblib:/app/demand_preprocessing_pipeline.joblib:ro,Z \
  ridecast-backend

# Wait for backend
echo "Waiting for backend..."
sleep 10

# Start frontend
echo "Starting frontend..."
podman run -d --name ridecast-frontend \
  --network ridecast-net \
  -p 3000:80 \
  -e REACT_APP_API_URL=http://localhost:8000 \
  ridecast-frontend

echo ""
echo "✅ Services started!"
echo "Frontend: http://localhost:3000"
echo "Backend: http://localhost:8000"
echo "API Docs: http://localhost:8000/docs"