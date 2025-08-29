"""
Data preprocessing pipeline for ride-hailing demand and cancellation prediction.
Handles feature engineering, encoding, normalization, and missing value imputation.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import joblib
from typing import Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DateTimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract datetime features from Date and Time columns."""
    
    def __init__(self, date_col: str = 'Date', time_col: str = 'Time'):
        self.date_col = date_col
        self.time_col = time_col
    
    def fit(self, X: pd.DataFrame, y=None):
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform Date and Time into useful features."""
        df = X.copy()
        
        # Combine date and time
        datetime_str = df[self.date_col].astype(str) + ' ' + df[self.time_col].astype(str)
        dt = pd.to_datetime(datetime_str, errors='coerce')
        
        # Extract features
        df['hour'] = dt.dt.hour
        df['weekday'] = dt.dt.weekday
        df['day_of_month'] = dt.dt.day
        df['month'] = dt.dt.month
        df['is_weekend'] = (dt.dt.weekday >= 5).astype(int)
        
        # Define peak hours (7-10 AM and 5-8 PM)
        df['is_peak'] = ((dt.dt.hour >= 7) & (dt.dt.hour <= 10) | 
                        (dt.dt.hour >= 17) & (dt.dt.hour <= 20)).astype(int)
        
        # Time since midnight in minutes
        df['minutes_since_midnight'] = dt.dt.hour * 60 + dt.dt.minute
        
        logger.info("DateTime features extracted successfully")
        return df


class CancellationTargetCreator(BaseEstimator, TransformerMixin):
    """Create binary cancellation target from booking status."""
    
    def __init__(self, status_col: str = 'Booking Status'):
        self.status_col = status_col
    
    def fit(self, X: pd.DataFrame, y=None):
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create cancellation target variable."""
        df = X.copy()
        
        # Create binary cancellation target
        # Assume cancelled if status contains 'cancel' or 'Cancel'
        df['is_cancelled'] = df[self.status_col].str.lower().str.contains('cancel', na=False).astype(int)
        
        logger.info(f"Cancellation target created. Cancellation rate: {df['is_cancelled'].mean():.3f}")
        return df


class DataPreprocessor:
    """Main preprocessing class for ride-hailing data."""
    
    def __init__(self):
        self.datetime_extractor = DateTimeFeatureExtractor()
        self.target_creator = CancellationTargetCreator()
        self.preprocessor = None
        self.feature_names = None
        
        # Define feature groups
        self.categorical_features = [
            'Vehicle Type', 'Pickup Location', 'Drop Location', 'Payment Method'
        ]
        
        self.continuous_features = [
            'Booking Value', 'Ride Distance', 'Driver Ratings', 'Customer Rating',
            'Avg VTAT', 'Avg CTAT', 'Cancelled Rides by Customer', 
            'Cancelled Rides by Driver', 'Incomplete Rides'
        ]
        
        self.datetime_features = [
            'hour', 'weekday', 'day_of_month', 'month', 'is_weekend', 
            'is_peak', 'minutes_since_midnight'
        ]
    
    def build_preprocessor(self) -> ColumnTransformer:
        """Build the preprocessing pipeline."""
        
        # Categorical preprocessing
        categorical_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Numerical preprocessing
        numerical_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Combine all features
        all_features = self.categorical_features + self.continuous_features + self.datetime_features
        
        preprocessor = ColumnTransformer([
            ('cat', categorical_transformer, self.categorical_features),
            ('num', numerical_transformer, self.continuous_features + self.datetime_features)
        ])
        
        return preprocessor
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Fit preprocessor and transform data."""
        logger.info("Starting data preprocessing...")
        
        # Extract datetime features
        df = self.datetime_extractor.fit_transform(df)
        
        # Create cancellation target
        df = self.target_creator.fit_transform(df)
        
        # Build and fit preprocessor
        self.preprocessor = self.build_preprocessor()
        
        # Select features for preprocessing
        feature_df = df[self.categorical_features + self.continuous_features + self.datetime_features]
        
        # Fit and transform
        X_processed = self.preprocessor.fit_transform(feature_df)
        
        # Store feature names for later use
        self._store_feature_names()
        
        # Get target variable
        y_cancellation = df['is_cancelled'].values
        
        logger.info(f"Preprocessing complete. Shape: {X_processed.shape}")
        return X_processed, y_cancellation
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted preprocessor."""
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        
        # Extract datetime features
        df = self.datetime_extractor.transform(df)
        
        # Select features
        feature_df = df[self.categorical_features + self.continuous_features + self.datetime_features]
        
        # Transform
        X_processed = self.preprocessor.transform(feature_df)
        
        return X_processed
    
    def _store_feature_names(self):
        """Store feature names after preprocessing."""
        try:
            # Get feature names from preprocessor
            cat_features = self.preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(self.categorical_features)
            num_features = self.continuous_features + self.datetime_features
            
            self.feature_names = list(cat_features) + num_features
        except Exception as e:
            logger.warning(f"Could not extract feature names: {e}")
            self.feature_names = None
    
    def save(self, filepath: str = 'preprocessing_pipeline.joblib'):
        """Save the preprocessing pipeline."""
        pipeline_data = {
            'preprocessor': self.preprocessor,
            'datetime_extractor': self.datetime_extractor,
            'target_creator': self.target_creator,
            'feature_names': self.feature_names,
            'categorical_features': self.categorical_features,
            'continuous_features': self.continuous_features,
            'datetime_features': self.datetime_features
        }
        joblib.dump(pipeline_data, filepath)
        logger.info(f"Preprocessing pipeline saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str = 'preprocessing_pipeline.joblib'):
        """Load a saved preprocessing pipeline."""
        pipeline_data = joblib.load(filepath)
        
        preprocessor = cls()
        preprocessor.preprocessor = pipeline_data['preprocessor']
        preprocessor.datetime_extractor = pipeline_data['datetime_extractor']
        preprocessor.target_creator = pipeline_data['target_creator']
        preprocessor.feature_names = pipeline_data['feature_names']
        preprocessor.categorical_features = pipeline_data['categorical_features']
        preprocessor.continuous_features = pipeline_data['continuous_features']
        preprocessor.datetime_features = pipeline_data['datetime_features']
        
        logger.info(f"Preprocessing pipeline loaded from {filepath}")
        return preprocessor


def create_demand_aggregation(df: pd.DataFrame, time_window: str = '1H') -> pd.DataFrame:
    """
    Create demand aggregation for demand prediction.
    Groups data by time windows and location to count bookings.
    """
    # Extract datetime features first
    extractor = DateTimeFeatureExtractor()
    df_with_datetime = extractor.fit_transform(df)
    
    # Create datetime column
    datetime_str = df['Date'].astype(str) + ' ' + df['Time'].astype(str)
    df_with_datetime['datetime'] = pd.to_datetime(datetime_str, errors='coerce')
    
    # Group by time window and location
    demand_df = df_with_datetime.groupby([
        pd.Grouper(key='datetime', freq=time_window),
        'Pickup Location'
    ]).agg({
        'Booking ID': 'count',  # Number of bookings (demand)
        'hour': 'first',
        'weekday': 'first',
        'is_peak': 'first',
        'is_weekend': 'first'
    }).reset_index()
    
    demand_df.rename(columns={'Booking ID': 'demand'}, inplace=True)
    demand_df['demand_target'] = demand_df['demand']
    
    logger.info(f"Demand aggregation created. Shape: {demand_df.shape}")
    return demand_df


class DemandPreprocessor:
    """Preprocessing class specifically for demand prediction data."""
    
    def __init__(self):
        self.preprocessor = None
        self.feature_names = None
        self.categorical_features = ['Pickup Location']
        self.continuous_features = ['hour', 'weekday', 'is_peak', 'is_weekend']
    
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit preprocessor and transform demand data."""
        # Prepare features
        features_df = df[self.categorical_features + self.continuous_features].copy()
        
        # Create preprocessing pipeline
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        continuous_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('cat', categorical_transformer, self.categorical_features),
                ('num', continuous_transformer, self.continuous_features)
            ]
        )
        
        # Fit and transform
        X_processed = self.preprocessor.fit_transform(features_df)
        
        # Store feature names
        try:
            cat_features = self.preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(self.categorical_features)
            num_features = self.continuous_features
            self.feature_names = list(cat_features) + num_features
        except Exception as e:
            logger.warning(f"Could not extract feature names: {e}")
            self.feature_names = None
        
        logger.info(f"Demand preprocessing complete. Shape: {X_processed.shape}")
        return X_processed
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new demand data."""
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        
        features_df = df[self.categorical_features + self.continuous_features].copy()
        return self.preprocessor.transform(features_df)
    
    def save(self, filepath: str = 'demand_preprocessing_pipeline.joblib'):
        """Save the demand preprocessing pipeline."""
        pipeline_data = {
            'preprocessor': self.preprocessor,
            'feature_names': self.feature_names,
            'categorical_features': self.categorical_features,
            'continuous_features': self.continuous_features,
            'pipeline_type': 'demand'
        }
        joblib.dump(pipeline_data, filepath)
        logger.info(f"Demand preprocessing pipeline saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str = 'demand_preprocessing_pipeline.joblib'):
        """Load a saved demand preprocessing pipeline."""
        pipeline_data = joblib.load(filepath)
        
        preprocessor = cls()
        preprocessor.preprocessor = pipeline_data['preprocessor']
        preprocessor.feature_names = pipeline_data['feature_names']
        preprocessor.categorical_features = pipeline_data['categorical_features']
        preprocessor.continuous_features = pipeline_data['continuous_features']
        
        logger.info(f"Demand preprocessing pipeline loaded from {filepath}")
        return preprocessor


if __name__ == "__main__":
    # Example usage
    print("Data preprocessing module for ride-hailing prediction")
