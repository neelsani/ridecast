"""
PyTorch model definitions for ride-hailing demand and cancellation prediction.
Includes MLP classifier for cancellations and MLP regressor for demand prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLPClassifier(nn.Module):
    """
    Multi-layer perceptron for binary classification (cancellation prediction).
    Uses ReLU activation, dropout for regularization, and sigmoid output.
    """
    
    def __init__(self, input_dim: int, hidden_dims: list = [128, 64], dropout: float = 0.3):
        super(MLPClassifier, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"MLPClassifier initialized with input_dim={input_dim}, hidden_dims={hidden_dims}")
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return prediction probabilities."""
        self.eval()
        with torch.no_grad():
            return self.forward(x)
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Return binary predictions."""
        probabilities = self.predict_proba(x)
        return (probabilities > threshold).float()


class MLPRegressor(nn.Module):
    """
    Multi-layer perceptron for regression (demand prediction).
    Uses ReLU activation and linear output.
    """
    
    def __init__(self, input_dim: int, hidden_dims: list = [128, 64], dropout: float = 0.2):
        super(MLPRegressor, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer (no activation for regression)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"MLPRegressor initialized with input_dim={input_dim}, hidden_dims={hidden_dims}")
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(x)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return predictions."""
        self.eval()
        with torch.no_grad():
            return self.forward(x)


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        self.should_stop = False
    
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            model: Model to save weights from
            
        Returns:
            bool: True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        
        else:
            self.counter += 1
        
        if self.counter >= self.patience:
            self.should_stop = True
            if self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
                logger.info("Restored best weights from early stopping")
        
        return self.should_stop


def save_model(model: nn.Module, filepath: str, model_info: Optional[dict] = None):
    """
    Save a PyTorch model with additional metadata.
    
    Args:
        model: PyTorch model to save
        filepath: Path to save the model
        model_info: Additional metadata to save with the model
    """
    save_dict = {
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
        'model_config': {
            'input_dim': model.input_dim,
            'hidden_dims': model.hidden_dims,
            'dropout': model.dropout
        }
    }
    
    if model_info:
        save_dict.update(model_info)
    
    torch.save(save_dict, filepath)
    logger.info(f"Model saved to {filepath}")


def load_model(filepath: str, model_class: type) -> nn.Module:
    """
    Load a PyTorch model from file.
    
    Args:
        filepath: Path to the saved model
        model_class: Class of the model to load
        
    Returns:
        Loaded PyTorch model
    """
    checkpoint = torch.load(filepath, map_location='cpu', weights_only=False)
    
    # Get model configuration
    config = checkpoint['model_config']
    
    # Create model instance
    model = model_class(**config)
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"Model loaded from {filepath}")
    return model


if __name__ == "__main__":
    # Example usage
    print("PyTorch models for ride-hailing prediction")
    
    # Test classifier
    input_dim = 50
    classifier = MLPClassifier(input_dim=input_dim)
    x = torch.randn(32, input_dim)
    output = classifier(x)
    print(f"Classifier output shape: {output.shape}")
    
    # Test regressor
    regressor = MLPRegressor(input_dim=input_dim)
    output = regressor(x)
    print(f"Regressor output shape: {output.shape}")
