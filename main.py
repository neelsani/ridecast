"""
Complete training pipeline for ride-hailing prediction models.
Includes data loading, preprocessing, training, and model saving.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

from models import MLPClassifier, MLPRegressor, save_model
from data_preprocessing import DataPreprocessor, DemandPreprocessor, create_demand_aggregation
from train import ModelTrainer, plot_training_history

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_and_explore_data(csv_path: str) -> pd.DataFrame:
    """
    Load and explore the ride-hailing dataset.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        Loaded DataFrame
    """
    logger.info(f"Loading data from {csv_path}")
    
    try:
        df = pd.read_csv(csv_path)
        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        
        # Basic exploration
        logger.info("Dataset overview:")
        logger.info(f"Columns: {list(df.columns)}")
        logger.info(f"Missing values per column:")
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            if missing_count > 0:
                logger.info(f"  {col}: {missing_count} ({missing_pct:.1f}%)")
        
        # Check booking status distribution
        if 'Booking Status' in df.columns:
            status_counts = df['Booking Status'].value_counts()
            logger.info(f"Booking Status distribution:")
            for status, count in status_counts.items():
                logger.info(f"  {status}: {count}")
        
        return df
        
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def prepare_cancellation_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for cancellation prediction.
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Tuple of (X, y) for cancellation prediction
    """
    logger.info("Preparing cancellation prediction data...")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Fit and transform data
    X, y = preprocessor.fit_transform(df)
    
    # Save preprocessor
    preprocessor.save('preprocessing_pipeline.joblib')
    
    logger.info(f"Cancellation data prepared. Features shape: {X.shape}, Target shape: {y.shape}")
    logger.info(f"Cancellation rate: {y.mean():.3f}")
    
    return X, y


def prepare_demand_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for demand prediction.
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Tuple of (X, y) for demand prediction
    """
    logger.info("Preparing demand prediction data...")
    
    # Create demand aggregation
    demand_df = create_demand_aggregation(df, time_window='1H')
    
    # Use the new DemandPreprocessor
    demand_preprocessor = DemandPreprocessor()
    X_demand = demand_preprocessor.fit_transform(demand_df)
    
    # Save the demand preprocessor
    demand_preprocessor.save('demand_preprocessing_pipeline.joblib')
    
    # Extract target
    y_demand = pd.to_numeric(demand_df['demand_target'], errors='coerce').fillna(0).values.astype(np.float32)
    
    logger.info(f"Demand data prepared. Features shape: {X_demand.shape}, Target shape: {y_demand.shape}")
    logger.info(f"Average demand: {y_demand.mean():.2f}, Max demand: {y_demand.max()}")
    
    return X_demand, y_demand


def train_cancellation_model(X: np.ndarray, y: np.ndarray, 
                           input_dim: int) -> Tuple[MLPClassifier, Dict]:
    """
    Train the cancellation prediction model.
    
    Args:
        X: Feature matrix
        y: Target vector
        input_dim: Number of input features
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    logger.info("Training cancellation model...")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Prepare data loaders
    train_loader, val_loader, test_loader = trainer.prepare_data_loaders(
        X, y, test_size=0.2, val_size=0.1, batch_size=64
    )
    
    # Initialize model
    model = MLPClassifier(
        input_dim=input_dim,
        hidden_dims=[128, 64, 32],
        dropout=0.3
    )
    
    # Train model
    history = trainer.train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=100,
        learning_rate=0.001,
        patience=15
    )
    
    # Evaluate on test set
    test_metrics = trainer.evaluate_classifier(model, test_loader)
    
    # Plot training history
    plot_training_history(history, 'Cancellation Classifier', 'plots/cancellation_training.png')
    
    # Save model
    os.makedirs('models', exist_ok=True)
    save_model(
        model, 
        'models/cancellation_model.pt',
        {
            'test_metrics': test_metrics,
            'training_history': history,
            'model_type': 'cancellation_classifier'
        }
    )
    
    logger.info("Cancellation model training completed and saved")
    return model, history


def train_demand_model(X: np.ndarray, y: np.ndarray, 
                      input_dim: int) -> Tuple[MLPRegressor, Dict]:
    """
    Train the demand prediction model.
    
    Args:
        X: Feature matrix
        y: Target vector
        input_dim: Number of input features
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    logger.info("Training demand model...")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Prepare data loaders
    train_loader, val_loader, test_loader = trainer.prepare_data_loaders(
        X, y, test_size=0.2, val_size=0.1, batch_size=64
    )
    
    # Initialize model
    model = MLPRegressor(
        input_dim=input_dim,
        hidden_dims=[128, 64, 32],
        dropout=0.2
    )
    
    # Train model
    history = trainer.train_regressor(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=100,
        learning_rate=0.001,
        patience=15
    )
    
    # Evaluate on test set
    test_metrics = trainer.evaluate_regressor(model, test_loader)
    
    # Plot training history
    plot_training_history(history, 'Demand Regressor', 'plots/demand_training.png')
    
    # Save model
    save_model(
        model, 
        'models/demand_model.pt',
        {
            'test_metrics': test_metrics,
            'training_history': history,
            'model_type': 'demand_regressor'
        }
    )
    
    logger.info("Demand model training completed and saved")
    return model, history


def create_sample_dataset(n_samples: int = 10000) -> pd.DataFrame:
    """
    Create a sample dataset for testing when real data is not available.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        Sample DataFrame with realistic ride-hailing data
    """
    logger.info(f"Creating sample dataset with {n_samples} samples...")
    
    np.random.seed(42)
    
    # Date range
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
    
    # Sample data
    data = []
    
    for i in range(n_samples):
        date = np.random.choice(dates)
        # Convert numpy datetime64 to Python datetime
        date = pd.to_datetime(date).to_pydatetime()
        hour = np.random.randint(0, 24)
        minute = np.random.randint(0, 60)
        
        # Peak hours have higher cancellation rates
        is_peak = (7 <= hour <= 10) or (17 <= hour <= 20)
        base_cancel_prob = 0.15 if is_peak else 0.08
        
        # Weekend effect
        is_weekend = date.weekday() >= 5
        if is_weekend:
            base_cancel_prob *= 1.2
        
        # Random factors
        vehicle_type = np.random.choice(['Sedan', 'SUV', 'Hatchback', 'Premium'], 
                                       p=[0.4, 0.3, 0.2, 0.1])
        pickup_location = np.random.choice(['Downtown', 'Airport', 'Mall', 'Residential', 'Business'], 
                                         p=[0.3, 0.2, 0.15, 0.25, 0.1])
        drop_location = np.random.choice(['Downtown', 'Airport', 'Mall', 'Residential', 'Business'])
        payment_method = np.random.choice(['Credit Card', 'Cash', 'Digital Wallet'], 
                                        p=[0.5, 0.3, 0.2])
        
        # Correlated features
        ride_distance = np.random.exponential(8) + 1  # km
        booking_value = ride_distance * np.random.uniform(1.5, 3.0) + np.random.normal(0, 2)
        booking_value = max(booking_value, 5.0)  # Minimum fare
        
        driver_rating = np.random.beta(8, 2) * 5  # Skewed towards higher ratings
        customer_rating = np.random.beta(7, 2) * 5
        
        # Cancellation logic
        cancel_factors = (
            (booking_value > 50) * 0.05 +  # Expensive rides
            (ride_distance > 20) * 0.03 +  # Long rides
            (driver_rating < 3.5) * 0.1 +  # Poor driver rating
            (vehicle_type == 'Premium') * -0.02  # Premium less likely to cancel
        )
        
        final_cancel_prob = min(max(base_cancel_prob + cancel_factors, 0.01), 0.5)
        is_cancelled = np.random.random() < final_cancel_prob
        
        booking_status = 'Cancelled' if is_cancelled else 'Completed'
        
        row = {
            'Date': date.strftime('%Y-%m-%d'),
            'Time': f"{hour:02d}:{minute:02d}:00",
            'Booking ID': f"BK{i+1:06d}",
            'Booking Status': booking_status,
            'Customer ID': f"CU{np.random.randint(1, 5000):04d}",
            'Vehicle Type': vehicle_type,
            'Pickup Location': pickup_location,
            'Drop Location': drop_location,
            'Avg VTAT': np.random.uniform(2, 8),
            'Avg CTAT': np.random.uniform(1, 6),
            'Cancelled Rides by Customer': np.random.poisson(2),
            'Reason for cancelling by Customer': 'Various' if is_cancelled else '',
            'Cancelled Rides by Driver': np.random.poisson(1),
            'Driver Cancellation Reason': '',
            'Incomplete Rides': np.random.poisson(0.5),
            'Incomplete Rides Reason': '',
            'Booking Value': round(booking_value, 2),
            'Ride Distance': round(ride_distance, 1),
            'Driver Ratings': round(driver_rating, 1),
            'Customer Rating': round(customer_rating, 1),
            'Payment Method': payment_method
        }
        
        data.append(row)
    
    df = pd.DataFrame(data)
    logger.info(f"Sample dataset created. Cancellation rate: {df['Booking Status'].str.contains('Cancel').mean():.3f}")
    
    return df


def main():
    """Main training pipeline."""
    logger.info("=== Starting Ride-Hailing ML Training Pipeline ===")
    
    # Create output directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Load or create data
    # First try to use the real NCR ride bookings data
    real_csv_path = 'ncr_ride_bookings.csv'
    csv_path = 'data/ride_hailing_data.csv'
    
    if os.path.exists(real_csv_path):
        logger.info("Found real NCR ride bookings dataset!")
        df = load_and_explore_data(real_csv_path)
    elif os.path.exists(csv_path):
        logger.info("Loading existing dataset...")
        df = load_and_explore_data(csv_path)
    else:
        logger.info("Real dataset not found. Creating sample dataset...")
        df = create_sample_dataset(n_samples=15000)
        df.to_csv(csv_path, index=False)
        logger.info(f"Sample dataset saved to {csv_path}")
    
    try:
        # 1. Prepare cancellation data and train model
        logger.info("\n=== CANCELLATION PREDICTION ===")
        X_cancel, y_cancel = prepare_cancellation_data(df)
        
        if X_cancel.shape[0] > 0:
            cancellation_model, cancel_history = train_cancellation_model(
                X_cancel, y_cancel, X_cancel.shape[1]
            )
        
        # 2. Prepare demand data and train model
        logger.info("\n=== DEMAND PREDICTION ===")
        X_demand, y_demand = prepare_demand_data(df)
        
        if X_demand.shape[0] > 0:
            demand_model, demand_history = train_demand_model(
                X_demand, y_demand, X_demand.shape[1]
            )
        
        logger.info("\n=== TRAINING COMPLETED SUCCESSFULLY ===")
        logger.info("Models saved:")
        logger.info("- models/cancellation_model.pt")
        logger.info("- models/demand_model.pt")
        logger.info("- preprocessing_pipeline.joblib")
        logger.info("- demand_preprocessing_pipeline.joblib")
        logger.info("\nTraining plots saved:")
        logger.info("- plots/cancellation_training.png")
        logger.info("- plots/demand_training.png")
        
        # Test inference
        logger.info("\n=== TESTING INFERENCE ===")
        from inference import create_sample_input, create_sample_demand_input, RideHailingPredictor
        
        try:
            predictor = RideHailingPredictor()
            predictor.load_models()
            
            # Test cancellation prediction
            sample_input = create_sample_input()
            cancellation_prob = predictor.predict_cancellation(sample_input)
            logger.info(f"Sample cancellation prediction - Probability: {cancellation_prob:.3f}")
            
            # Test demand prediction
            sample_demand_input = create_sample_demand_input()
            demand_pred = predictor.predict_demand(sample_demand_input)
            logger.info(f"Sample demand prediction - Demand: {demand_pred:.2f}")
            
        except Exception as e:
            logger.warning(f"Inference test failed: {str(e)}")
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
