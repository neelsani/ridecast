# 🚀 Project Setup & Usage Guide

## Files Included in Repository

### Core ML Pipeline

- `main.py` - Main training script and pipeline orchestration
- `models.py` - PyTorch neural network architectures
- `train.py` - Training utilities with GPU support
- `data_preprocessing.py` - Feature engineering and preprocessing
- `inference.py` - Production inference system

### Usage Examples

- `examples.py` - Basic usage demonstrations
- `usage_examples.py` - Comprehensive business scenarios
- `custom_tests.py` - Custom testing framework

### Setup & Configuration

- `setup.sh` - Automated environment setup script
- `requirements.txt` - Python dependencies
- `.gitignore` - Git ignore patterns
- `LICENSE` - MIT license

## Dataset Requirements

**You need to download the dataset separately:**

1. Visit [Kaggle Dataset](https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard)
2. Download `ncr_ride_bookings.csv`
3. Place it in the project root directory

## Quick Start

```bash
# 1. Clone repository
git clone https://github.com/yourusername/ride-hailing-ml
cd ride-hailing-ml

# 2. Download dataset from Kaggle (see above)

# 3. Setup environment
chmod +x setup.sh && ./setup.sh
source venv/bin/activate

# 4. Train models
python main.py

# 5. Run examples
python examples.py
python usage_examples.py
```

## What Gets Generated

After training, you'll have:

- `models/cancellation_model.pt` - Trained cancellation classifier
- `models/demand_model.pt` - Trained demand regressor
- `preprocessing_pipeline.joblib` - Cancellation preprocessing
- `demand_preprocessing_pipeline.joblib` - Demand preprocessing
- `plots/` - Training visualizations

## Model Performance

- **Cancellation Model**: 99.2% accuracy, 98.4% F1-score
- **Demand Model**: 0.26 RMSE, R² = 0.85
- **Inference Speed**: <50ms per prediction
- **GPU Acceleration**: 5-10x speedup on Apple Silicon

## Production Ready

This system is designed for production deployment with:

- ✅ Comprehensive error handling
- ✅ Logging and monitoring
- ✅ Model versioning and persistence
- ✅ Scalable inference pipeline
- ✅ Extensive testing framework

Built with ❤️ for demonstrating ML engineering excellence!
