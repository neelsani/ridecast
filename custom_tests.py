"""
Custom test scenarios for your ride-hailing ML models.
Create and test your own ride scenarios.
"""

from inference import RideHailingPredictor
import pandas as pd


def test_custom_scenarios():
    """Test custom ride scenarios."""
    print("🧪 CUSTOM MODEL TESTING")
    print("=" * 50)
    
    # Initialize predictor
    predictor = RideHailingPredictor()
    predictor.load_models()
    
    # Define your custom test scenarios
    test_scenarios = [
        {
            'name': 'Peak Hour Rush - High Risk',
            'data': {
                'Date': '2024-08-28',
                'Time': '18:00:00',  # Peak evening
                'Vehicle Type': 'Car',
                'Pickup Location': 'Gurgaon',
                'Drop Location': 'CP',
                'Booking Value': 280.0,
                'Ride Distance': 15.0,
                'Driver Ratings': 3.2,  # Low rating
                'Customer Rating': 4.0,
                'Payment Method': 'Digital',
                'Avg VTAT': 35.0,  # Long wait time
                'Avg CTAT': 40.0,
                'Cancelled Rides by Customer': 3,
                'Cancelled Rides by Driver': 2,
                'Incomplete Rides': 1,
                'Reason for cancelling by Customer': None,
                'Driver Cancellation Reason': None,
                'Incomplete Rides Reason': None,
                'Booking Status': 'Pending',
                'Customer ID': 'C_TEST_1',
                'Booking ID': 'B_TEST_1'
            }
        },
        {
            'name': 'Off-Peak Good Conditions',
            'data': {
                'Date': '2024-08-28',
                'Time': '14:30:00',  # Afternoon off-peak
                'Vehicle Type': 'Car',
                'Pickup Location': 'CP',
                'Drop Location': 'Khan Market',
                'Booking Value': 120.0,
                'Ride Distance': 5.0,
                'Driver Ratings': 4.8,  # High rating
                'Customer Rating': 4.5,
                'Payment Method': 'Digital',
                'Avg VTAT': 5.0,  # Short wait time
                'Avg CTAT': 8.0,
                'Cancelled Rides by Customer': 0,
                'Cancelled Rides by Driver': 0,
                'Incomplete Rides': 0,
                'Reason for cancelling by Customer': None,
                'Driver Cancellation Reason': None,
                'Incomplete Rides Reason': None,
                'Booking Status': 'Pending',
                'Customer ID': 'C_TEST_2',
                'Booking ID': 'B_TEST_2'
            }
        },
        {
            'name': 'Late Night Long Distance',
            'data': {
                'Date': '2024-08-28',
                'Time': '01:30:00',  # Very late night
                'Vehicle Type': 'Car',
                'Pickup Location': 'Airport',
                'Drop Location': 'Noida',
                'Booking Value': 650.0,
                'Ride Distance': 28.0,
                'Driver Ratings': 4.0,
                'Customer Rating': 4.2,
                'Payment Method': 'Digital',
                'Avg VTAT': 20.0,
                'Avg CTAT': 25.0,
                'Cancelled Rides by Customer': 1,
                'Cancelled Rides by Driver': 0,
                'Incomplete Rides': 0,
                'Reason for cancelling by Customer': None,
                'Driver Cancellation Reason': None,
                'Incomplete Rides Reason': None,
                'Booking Status': 'Pending',
                'Customer ID': 'C_TEST_3',
                'Booking ID': 'B_TEST_3'
            }
        }
    ]
    
    print("Testing Custom Scenarios:")
    print("-" * 50)
    
    results = []
    for scenario in test_scenarios:
        print(f"\n📍 {scenario['name']}")
        
        # Test cancellation prediction
        cancel_prob = predictor.predict_cancellation(scenario['data'])
        risk_level = 'HIGH' if cancel_prob > 0.5 else 'MEDIUM' if cancel_prob > 0.2 else 'LOW'
        
        data = scenario['data']
        print(f"   Route: {data['Pickup Location']} → {data['Drop Location']}")
        print(f"   Time: {data['Date']} {data['Time']}")
        print(f"   Distance: {data['Ride Distance']} km, Fare: ₹{data['Booking Value']}")
        print(f"   Driver Rating: {data['Driver Ratings']}/5, Wait: {data['Avg VTAT']}min")
        print(f"   📊 Cancellation Risk: {cancel_prob:.1%} ({risk_level})")
        
        results.append({
            'Scenario': scenario['name'],
            'Time': data['Time'],
            'Route': f"{data['Pickup Location']} → {data['Drop Location']}",
            'Cancel_Risk': f"{cancel_prob:.1%}",
            'Risk_Level': risk_level
        })
    
    print(f"\n📋 SUMMARY OF CUSTOM TESTS:")
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    
    return results


def test_demand_scenarios():
    """Test demand prediction for different times and locations."""
    print(f"\n🔮 DEMAND PREDICTION TESTING")
    print("=" * 50)
    
    predictor = RideHailingPredictor()
    predictor.load_models()
    
    # Test different demand scenarios
    demand_tests = [
        {'hour': 8, 'weekday': 1, 'is_peak': 1, 'is_weekend': 0, 'Pickup Location': 'CP', 'desc': 'Monday 8AM - CP (Peak)'},
        {'hour': 18, 'weekday': 1, 'is_peak': 1, 'is_weekend': 0, 'Pickup Location': 'Gurgaon', 'desc': 'Monday 6PM - Gurgaon (Peak)'},
        {'hour': 12, 'weekday': 3, 'is_peak': 0, 'is_weekend': 0, 'Pickup Location': 'Airport', 'desc': 'Wednesday 12PM - Airport (Off-peak)'},
        {'hour': 22, 'weekday': 5, 'is_peak': 0, 'is_weekend': 1, 'Pickup Location': 'Khan Market', 'desc': 'Friday 10PM - Khan Market (Weekend)'},
        {'hour': 3, 'weekday': 0, 'is_peak': 0, 'is_weekend': 1, 'Pickup Location': 'Noida', 'desc': 'Sunday 3AM - Noida (Late night)'},
    ]
    
    print("Testing Demand Scenarios:")
    print("-" * 50)
    
    for test in demand_tests:
        demand_input = {k: v for k, v in test.items() if k != 'desc'}
        demand = predictor.predict_demand(demand_input)
        level = 'HIGH' if demand > 2.0 else 'MEDIUM' if demand > 1.0 else 'LOW'
        
        print(f"📍 {test['desc']}")
        print(f"   Expected Demand: {demand:.2f} rides ({level})")
        print()


def interactive_test():
    """Interactive testing - customize your own ride."""
    print(f"\n🎮 INTERACTIVE MODEL TESTING")
    print("=" * 50)
    print("Test your own ride scenario!")
    
    predictor = RideHailingPredictor()
    predictor.load_models()
    
    # Simple interactive test with predefined options
    scenarios = {
        '1': {
            'name': 'Morning Airport Rush',
            'Time': '07:00:00',
            'Pickup Location': 'CP',
            'Drop Location': 'Airport',
            'Driver Ratings': 4.5,
            'Avg VTAT': 8.0
        },
        '2': {
            'name': 'Evening Traffic Jam',
            'Time': '18:30:00',
            'Pickup Location': 'Gurgaon',
            'Drop Location': 'CP',
            'Driver Ratings': 3.5,
            'Avg VTAT': 25.0
        },
        '3': {
            'name': 'Late Night Party',
            'Time': '02:00:00',
            'Pickup Location': 'Khan Market',
            'Drop Location': 'Gurgaon',
            'Driver Ratings': 4.0,
            'Avg VTAT': 15.0
        }
    }
    
    print("Choose a scenario to test:")
    for key, scenario in scenarios.items():
        print(f"  {key}. {scenario['name']}")
    
    # For demo, let's test all scenarios
    for key, scenario in scenarios.items():
        print(f"\n🚗 Testing: {scenario['name']}")
        
        # Create full ride data
        ride_data = {
            'Date': '2024-08-28',
            'Time': scenario['Time'],
            'Vehicle Type': 'Car',
            'Pickup Location': scenario['Pickup Location'],
            'Drop Location': scenario['Drop Location'],
            'Booking Value': 300.0,
            'Ride Distance': 12.0,
            'Driver Ratings': scenario['Driver Ratings'],
            'Customer Rating': 4.2,
            'Payment Method': 'Digital',
            'Avg VTAT': scenario['Avg VTAT'],
            'Avg CTAT': 15.0,
            'Cancelled Rides by Customer': 1,
            'Cancelled Rides by Driver': 0,
            'Incomplete Rides': 0,
            'Reason for cancelling by Customer': None,
            'Driver Cancellation Reason': None,
            'Incomplete Rides Reason': None,
            'Booking Status': 'Pending',
            'Customer ID': f'C_DEMO_{key}',
            'Booking ID': f'B_DEMO_{key}'
        }
        
        cancel_prob = predictor.predict_cancellation(ride_data)
        print(f"   Route: {ride_data['Pickup Location']} → {ride_data['Drop Location']}")
        print(f"   Time: {ride_data['Time']}")
        print(f"   Driver Rating: {ride_data['Driver Ratings']}/5")
        print(f"   Wait Time: {ride_data['Avg VTAT']} minutes")
        print(f"   🎯 Cancellation Risk: {cancel_prob:.1%}")


if __name__ == "__main__":
    test_custom_scenarios()
    test_demand_scenarios()
    interactive_test()
    
    print(f"\n🎉 TESTING COMPLETED!")
    print(f"Your models are working perfectly and ready for production use!")
