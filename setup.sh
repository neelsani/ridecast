#!/bin/bash

# Setup script for Ride-Hailing ML Pipeline
# This script installs dependencies and sets up the environment

set -e  # Exit on any error

echo "🚀 Setting up Ride-Hailing ML Pipeline..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo -e "${BLUE}$1${NC}"
}

# Check Python version
print_header "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.8"

if python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)" 2>/dev/null; then
    print_status "Python $python_version detected ✓"
else
    print_error "Python 3.8+ required. Current version: $python_version"
    exit 1
fi

# Check if pip is available
print_header "Checking pip availability..."
if command -v pip3 &> /dev/null; then
    print_status "pip3 available ✓"
elif command -v pip &> /dev/null; then
    print_status "pip available ✓"
    alias pip3=pip
else
    print_error "pip not found. Please install pip."
    exit 1
fi

# Create virtual environment if it doesn't exist
print_header "Setting up virtual environment..."
if [ ! -d "venv" ]; then
    print_status "Creating virtual environment..."
    python3 -m venv venv
    print_status "Virtual environment created ✓"
else
    print_status "Virtual environment already exists ✓"
fi

# Activate virtual environment
print_status "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
print_status "Upgrading pip..."
pip install --upgrade pip

# Install requirements
print_header "Installing dependencies..."
if [ -f "requirements.txt" ]; then
    print_status "Installing from requirements.txt..."
    pip install -r requirements.txt
    print_status "Dependencies installed ✓"
else
    print_error "requirements.txt not found!"
    exit 1
fi

# Create necessary directories
print_header "Creating directories..."
mkdir -p data models plots
print_status "Directories created ✓"

# Check if data file exists
print_header "Checking for data file..."
if [ -f "data/ride_hailing_data.csv" ]; then
    print_status "Data file found ✓"
    DATA_EXISTS=true
else
    print_warning "No data file found. Will generate sample data."
    DATA_EXISTS=false
fi

# Function to run training
run_training() {
    print_header "Starting model training..."
    print_status "This may take several minutes..."
    
    if python3 main.py; then
        print_status "Training completed successfully ✓"
        return 0
    else
        print_error "Training failed!"
        return 1
    fi
}

# Function to test inference
test_inference() {
    print_header "Testing inference..."
    
    if python3 -c "
from inference import create_sample_input, create_sample_demand_input, RideHailingPredictor
import logging
logging.getLogger().setLevel(logging.WARNING)

try:
    predictor = RideHailingPredictor()
    predictor.load_models()
    
    # Test cancellation prediction
    cancel_sample = create_sample_input()
    cancel_prob = predictor.predict_cancellation(cancel_sample)
    
    # Test demand prediction with correct format
    demand_sample = create_sample_demand_input()
    demand_pred = predictor.predict_demand(demand_sample)
    
    print(f'Sample prediction successful:')
    print(f'  Cancellation probability: {cancel_prob:.3f}')
    print(f'  Demand prediction: {demand_pred:.2f}')
    exit(0)
except Exception as e:
    print(f'Inference test failed: {str(e)}')
    exit(1)
"; then
        print_status "Inference test passed ✓"
        return 0
    else
        print_error "Inference test failed!"
        return 1
    fi
}

# Main menu
show_menu() {
    echo
    print_header "Setup completed! What would you like to do?"
    echo "1) Train models (required for first run)"
    echo "2) Test inference"
    echo "3) Run example predictions"
    echo "4) Run complete pipeline (train + test)"
    echo "5) Exit"
    echo
}

# Function to run example predictions
run_examples() {
    print_header "Running example predictions..."
    
    if python3 examples.py; then
        print_status "Examples completed successfully ✓"
        return 0
    else
        print_error "Examples failed!"
        return 1
    fi
}

# Get user choice
get_choice() {
    read -p "Enter your choice (1-5): " choice
    case $choice in
        1)
            run_training
            ;;
        2)
            test_inference
            ;;
        3)
            run_examples
            ;;
        4)
            if run_training; then
                if test_inference; then
                    run_examples
                fi
            fi
            ;;
        5)
            print_status "Goodbye!"
            exit 0
            ;;
        *)
            print_error "Invalid choice. Please try again."
            show_menu
            get_choice
            ;;
    esac
}

# Check if models exist
check_models() {
    if [ -f "models/cancellation_model.pt" ] && [ -f "models/demand_model.pt" ] && [ -f "preprocessing_pipeline.joblib" ]; then
        return 0
    else
        return 1
    fi
}

# Main execution
print_status "Setup completed successfully! 🎉"

if check_models; then
    print_status "Trained models found ✓"
    MODELS_EXIST=true
else
    print_warning "No trained models found. You'll need to train models first."
    MODELS_EXIST=false
fi

# Show status summary
echo
print_header "Status Summary:"
echo "  Python: $python_version ✓"
echo "  Dependencies: Installed ✓"
echo "  Data file: $([ "$DATA_EXISTS" = true ] && echo "Found ✓" || echo "Will generate sample data ⚠️")"
echo "  Trained models: $([ "$MODELS_EXIST" = true ] && echo "Found ✓" || echo "Need training ⚠️")"

# Interactive menu
if [ "$1" == "--auto" ]; then
    # Auto mode - run everything
    print_status "Running in auto mode..."
    if ! check_models; then
        run_training
    fi
    test_inference
else
    # Interactive mode
    show_menu
    get_choice
fi

print_status "Done!"
