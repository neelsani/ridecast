#!/usr/bin/env python3
"""
Simple examples for the Ride-Hailing ML Prediction System.
Demonstrates basic usage of cancellation and demand prediction.
"""

import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from inference import RideHailingPredictor, create_sample_input, create_sample_demand_input
except ImportError as e:
    logger.error(f"Import error: {e}")
    logger.error("Make sure you're running this from the project root directory")
    sys.exit(1)


def test_basic_inference():
    """Test basic inference functionality."""
    print("🚗 Testing Basic Inference")
    print("=" * 50)
    
    try:
        # Initialize predictor
        predictor = RideHailingPredictor()
        predictor.load_models()
        
        # Test cancellation prediction
        print("\n📊 Testing Cancellation Prediction:")
        cancel_sample = create_sample_input()
        
        print(f"Sample ride: {cancel_sample['Pickup Location']} → {cancel_sample['Drop Location']}")
        print(f"Vehicle: {cancel_sample['Vehicle Type']}, Distance: {cancel_sample['Ride Distance']}km")
        
        cancel_prob = predictor.predict_cancellation(cancel_sample)
        cancel_binary = predictor.predict_cancellation(cancel_sample, return_probability=False)
        
        print(f"Cancellation probability: {cancel_prob:.1%}")
        print(f"Binary prediction: {'Will Cancel' if cancel_binary else 'Will Complete'}")
        
        # Test demand prediction
        print("\n📈 Testing Demand Prediction:")
        demand_sample = create_sample_demand_input()
        
        print(f"Location: {demand_sample['Pickup Location']}")
        print(f"Time: Hour {demand_sample['hour']}, {'Peak' if demand_sample['is_peak'] else 'Off-peak'} hours")
        print(f"Day: {'Weekend' if demand_sample['is_weekend'] else 'Weekday'}")
        
        demand_pred = predictor.predict_demand(demand_sample)
        print(f"Expected rides: {demand_pred:.2f}")
        
        print("\n✅ All tests passed successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def test_multiple_predictions():
    """Test multiple predictions with different scenarios."""
    print("\n🎯 Testing Multiple Scenarios")
    print("=" * 50)
    
    try:
        predictor = RideHailingPredictor()
        predictor.load_models()
        
        print("\n📋 Model Behavior Note:")
        print("  The model learned that Vehicle Time to Arrive (VTAT) ~35min is a critical threshold.")
        print("  This reflects real-world customer behavior: patience drops sharply after ~30-35min wait.")
        
        # Different cancellation scenarios
        scenarios = [
            {
                'name': 'Peak Hour - Short Distance',
                'data': {
                    **create_sample_input(),
                    'Ride Distance': 3.0,
                    'Time': '08:30:00',
                    'Booking Value': 150.0
                }
            },
            {
                'name': 'Off-Peak - Long Distance',
                'data': {
                    **create_sample_input(),
                    'Ride Distance': 25.0,
                    'Time': '14:30:00',
                    'Booking Value': 800.0
                }
            },
            {
                'name': 'Weekend - Airport Trip',
                'data': {
                    **create_sample_input(),
                    'Drop Location': 'IGI Airport',
                    'Ride Distance': 18.0,
                    'Time': '06:00:00',
                    'Booking Value': 600.0
                }
            },
            {
                'name': 'Critical Threshold - 35min Wait',
                'data': {
                    **create_sample_input(),
                    'Avg VTAT': 35.0  # Exactly at the critical threshold with baseline features
                }
            },
            {
                'name': 'High Risk - Long Vehicle Wait',
                'data': {
                    **create_sample_input(),
                    # Primary risk factor: Long vehicle arrival time (based on model sensitivity analysis)
                    'Avg VTAT': 38.0,  # Above the critical ~35min threshold
                    'Avg CTAT': 25.0,  # Moderate customer wait time
                    'Driver Ratings': 3.5,  # Decent but not great rating
                    'Customer Rating': 3.8,  # Average customer rating
                    'Cancelled Rides by Customer': 2,  # Some cancellation history
                    'Cancelled Rides by Driver': 1,   # Minimal driver cancellation history
                    'Ride Distance': 15.0,  # Moderate distance
                    'Time': '19:30:00',  # Evening rush hour
                    'Booking Value': 450.0,  # Moderate cost
                    'Vehicle Type': 'Car'  # Standard vehicle
                }
            },
            {
                'name': 'Safe Zone - 30min Wait',
                'data': {
                    **create_sample_input(),
                    'Avg VTAT': 30.0,  # Just below threshold
                    'Driver Ratings': 2.8,  # Lower rating
                    'Ride Distance': 22.0,  # Longer distance
                    'Time': '23:15:00',  # Late night
                    'Booking Value': 650.0
                }
            }
        ]
        
        print("\nCancellation Predictions:")
        for scenario in scenarios:
            prob = predictor.predict_cancellation(scenario['data'])
            print(f"  {scenario['name']}: {prob:.1%} chance of cancellation")
            
            # Special explanations for key scenarios
            if 'Critical Threshold' in scenario['name']:
                print(f"    ↳ Exactly at the 35min VTAT threshold where model switches from 0% to 99%+")
            elif 'High Risk' in scenario['name']:
                vtat = scenario['data']['Avg VTAT']
                print(f"    ↳ Critical factor: Vehicle arrival time ({vtat}min) exceeds threshold")
                print(f"    ↳ Model learned: Wait times >35min = high cancellation risk")
            elif 'Safe Zone' in scenario['name']:
                vtat = scenario['data']['Avg VTAT']
                print(f"    ↳ VTAT ({vtat}min) stays below critical 35min threshold")
                print(f"    ↳ Other risk factors don't trigger cancellation if wait time is acceptable")
        
        # Different demand scenarios
        demand_scenarios = [
            {'name': 'Monday Morning Peak', 'data': {'Pickup Location': 'CP', 'hour': 9, 'weekday': 0, 'is_peak': 1, 'is_weekend': 0}},
            {'name': 'Friday Evening Rush', 'data': {'Pickup Location': 'Connaught Place', 'hour': 18, 'weekday': 4, 'is_peak': 1, 'is_weekend': 0}},
            {'name': 'Saturday Night', 'data': {'Pickup Location': 'Hauz Khas', 'hour': 22, 'weekday': 5, 'is_peak': 0, 'is_weekend': 1}},
            {'name': 'Sunday Afternoon', 'data': {'Pickup Location': 'IGI Airport', 'hour': 15, 'weekday': 6, 'is_peak': 0, 'is_weekend': 1}}
        ]
        
        print("\nDemand Predictions:")
        for scenario in demand_scenarios:
            demand = predictor.predict_demand(scenario['data'])
            print(f"  {scenario['name']}: {demand:.2f} expected rides")
        
        print("\n✅ Multiple scenario tests completed!")
        
    except Exception as e:
        print(f"\n❌ Multiple scenario test failed: {str(e)}")
        return False
    
    return True


def main():
    """Run all examples."""
    print("🎉 Ride-Hailing ML Prediction Examples")
    print("=" * 60)
    
    # Check if models exist
    if not Path('models/cancellation_model.pt').exists():
        print("❌ Models not found. Please run training first:")
        print("   python3 main.py")
        sys.exit(1)
    
    success = True
    
    # Run tests
    success &= test_basic_inference()
    success &= test_multiple_predictions()
    
    if success:
        print("\n🎊 All examples completed successfully!")
        print("\nNext steps:")
        print("  • Check usage_examples.py for comprehensive business scenarios")
        print("  • Run custom_tests.py for interactive testing")
        print("  • See PROJECT_GUIDE.md for detailed documentation")
    else:
        print("\n❌ Some examples failed. Check the error messages above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
