import sys
import os

# Add backend directory to path
sys.path.append(os.path.join(os.getcwd(), 'backend'))

from models.bitcoin import get_prediction_data, train_model

print("Testing Bitcoin Real-Time Data Integration...")

try:
    # Try to get prediction data
    # This might trigger training if model doesn't exist
    data = get_prediction_data()
    
    if "error" in data:
        print(f"Error: {data['error']}")
        if "traceback" in data:
            print(data['traceback'])
    else:
        print("Success!")
        print(f"Prediction: ${data['prediction']:.2f}")
        print(f"History points: {len(data['history'])}")
        print(f"Latest data point: {data['history'][-1]}")
        
except Exception as e:
    print(f"Test Failed: {e}")
    import traceback
    traceback.print_exc()
