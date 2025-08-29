"""
Training script for ride-hailing demand and cancellation prediction models.
Handles data splitting, model training, validation, and saving.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
import matplotlib.pyplot as plt
import logging
from typing import Tuple, Dict, List
import os

from models import MLPClassifier, MLPRegressor, EarlyStopping, save_model
from data_preprocessing import DataPreprocessor, create_demand_aggregation

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trainer class for PyTorch models with comprehensive logging and validation."""
    
    def __init__(self, device: str = None):
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'mps'  # Apple Silicon GPU
            else:
                self.device = 'cpu'
        else:
            self.device = device
        logger.info(f"Using device: {self.device}")
        
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
    
    def prepare_data_loaders(self, X: np.ndarray, y: np.ndarray, 
                           test_size: float = 0.2, val_size: float = 0.1, 
                           batch_size: int = 64, random_state: int = 42) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Split data and create PyTorch DataLoaders.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data for testing
            val_size: Proportion of remaining data for validation
            batch_size: Batch size for DataLoaders
            random_state: Random seed
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
        )
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)
        
        # Create datasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        logger.info(f"Data split - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        
        return train_loader, val_loader, test_loader
    
    def train_classifier(self, model: MLPClassifier, train_loader: DataLoader, 
                        val_loader: DataLoader, epochs: int = 100, 
                        learning_rate: float = 0.001, patience: int = 15) -> Dict:
        """
        Train the cancellation classifier.
        
        Args:
            model: MLPClassifier instance
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Maximum number of epochs
            learning_rate: Learning rate for optimizer
            patience: Early stopping patience
            
        Returns:
            Dictionary with training history
        """
        model.to(self.device)
        
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        early_stopping = EarlyStopping(patience=patience)
        
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
        
        logger.info("Starting classifier training...")
        
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_predictions = []
            train_targets = []
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_predictions.extend((outputs > 0.5).cpu().numpy())
                train_targets.extend(batch_y.cpu().numpy())
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_predictions = []
            val_targets = []
            
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    
                    val_loss += loss.item()
                    val_predictions.extend((outputs > 0.5).cpu().numpy())
                    val_targets.extend(batch_y.cpu().numpy())
            
            # Calculate metrics
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            train_acc = accuracy_score(train_targets, train_predictions)
            val_acc = accuracy_score(val_targets, val_predictions)
            val_f1 = f1_score(val_targets, val_predictions)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_metrics.append(train_acc)
            self.val_metrics.append(val_acc)
            
            # Log progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, "
                           f"Val Loss: {val_loss:.4f}, Train Acc: {train_acc:.4f}, "
                           f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Early stopping
            if early_stopping(val_loss, model):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_metrics,
            'val_accuracies': self.val_metrics
        }
    
    def train_regressor(self, model: MLPRegressor, train_loader: DataLoader, 
                       val_loader: DataLoader, epochs: int = 100, 
                       learning_rate: float = 0.001, patience: int = 15) -> Dict:
        """
        Train the demand regressor.
        
        Args:
            model: MLPRegressor instance
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Maximum number of epochs
            learning_rate: Learning rate for optimizer
            patience: Early stopping patience
            
        Returns:
            Dictionary with training history
        """
        model.to(self.device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        early_stopping = EarlyStopping(patience=patience)
        
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
        
        logger.info("Starting regressor training...")
        
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_predictions = []
            train_targets = []
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_predictions.extend(outputs.detach().cpu().numpy())
                train_targets.extend(batch_y.detach().cpu().numpy())
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_predictions = []
            val_targets = []
            
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    
                    val_loss += loss.item()
                    val_predictions.extend(outputs.cpu().numpy())
                    val_targets.extend(batch_y.cpu().numpy())
            
            # Calculate metrics
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            train_rmse = np.sqrt(mean_squared_error(train_targets, train_predictions))
            val_rmse = np.sqrt(mean_squared_error(val_targets, val_predictions))
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_metrics.append(train_rmse)
            self.val_metrics.append(val_rmse)
            
            # Log progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, "
                           f"Val Loss: {val_loss:.4f}, Train RMSE: {train_rmse:.4f}, "
                           f"Val RMSE: {val_rmse:.4f}")
            
            # Early stopping
            if early_stopping(val_loss, model):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_rmse': self.train_metrics,
            'val_rmse': self.val_metrics
        }
    
    def evaluate_classifier(self, model: MLPClassifier, test_loader: DataLoader) -> Dict:
        """Evaluate classifier on test set."""
        model.eval()
        test_predictions = []
        test_targets = []
        test_probabilities = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                outputs = model(batch_x)
                predictions = (outputs > 0.5).float()
                
                test_predictions.extend(predictions.cpu().numpy())
                test_targets.extend(batch_y.cpu().numpy())
                test_probabilities.extend(outputs.cpu().numpy())
        
        metrics = {
            'accuracy': accuracy_score(test_targets, test_predictions),
            'precision': precision_score(test_targets, test_predictions),
            'recall': recall_score(test_targets, test_predictions),
            'f1': f1_score(test_targets, test_predictions)
        }
        
        logger.info(f"Test Metrics - Accuracy: {metrics['accuracy']:.4f}, "
                   f"Precision: {metrics['precision']:.4f}, "
                   f"Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}")
        
        return metrics
    
    def evaluate_regressor(self, model: MLPRegressor, test_loader: DataLoader) -> Dict:
        """Evaluate regressor on test set."""
        model.eval()
        test_predictions = []
        test_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                outputs = model(batch_x)
                
                test_predictions.extend(outputs.cpu().numpy())
                test_targets.extend(batch_y.cpu().numpy())
        
        mse = mean_squared_error(test_targets, test_predictions)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(np.array(test_targets) - np.array(test_predictions)))
        
        metrics = {
            'mse': mse,
            'rmse': rmse,
            'mae': mae
        }
        
        logger.info(f"Test Metrics - MSE: {metrics['mse']:.4f}, "
                   f"RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}")
        
        return metrics


def plot_training_history(history: Dict, model_type: str, save_path: str = None):
    """Plot training history."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot losses
    ax1.plot(history['train_losses'], label='Train Loss')
    ax1.plot(history['val_losses'], label='Validation Loss')
    ax1.set_title(f'{model_type} - Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot metrics
    if 'train_accuracies' in history:
        ax2.plot(history['train_accuracies'], label='Train Accuracy')
        ax2.plot(history['val_accuracies'], label='Validation Accuracy')
        ax2.set_ylabel('Accuracy')
        ax2.set_title(f'{model_type} - Training and Validation Accuracy')
    else:
        ax2.plot(history['train_rmse'], label='Train RMSE')
        ax2.plot(history['val_rmse'], label='Validation RMSE')
        ax2.set_ylabel('RMSE')
        ax2.set_title(f'{model_type} - Training and Validation RMSE')
    
    ax2.set_xlabel('Epoch')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history plot saved to {save_path}")
    
    plt.show()


def main():
    """Main training function."""
    # Example usage - you would replace this with actual data loading
    logger.info("Starting training pipeline...")
    
    # Create output directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    
    # This is a placeholder - replace with actual data loading
    print("Note: Replace this section with actual data loading from your CSV file")
    print("Expected CSV columns:", [
        'Date', 'Time', 'Booking ID', 'Booking Status', 'Customer ID', 'Vehicle Type',
        'Pickup Location', 'Drop Location', 'Avg VTAT', 'Avg CTAT',
        'Cancelled Rides by Customer', 'Reason for cancelling by Customer',
        'Cancelled Rides by Driver', 'Driver Cancellation Reason',
        'Incomplete Rides', 'Incomplete Rides Reason',
        'Booking Value', 'Ride Distance', 'Driver Ratings', 'Customer Rating',
        'Payment Method'
    ])


if __name__ == "__main__":
    main()
