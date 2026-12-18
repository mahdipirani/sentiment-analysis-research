import pandas as pd
import numpy as np
import joblib

# Feature names - MUST match training data exactly
FEATURE_NAMES = [
    'Kindly Rate your Sleep Quality',
    'How many times a week do you suffer headaches?',
    'How would you rate you academic performance?',
    'how would you rate your study load?',
    'How many times a week you practice extracurricular activities?'
]

def predict_stress_level(input_data):
    """
    Predict stress level from input data.
    Input: DataFrame with columns matching FEATURE_NAMES
    Output: Predicted stress level (1-5)
    """
    # Load model and scaler
    model = joblib.load('stress_model.pkl')
    scaler = joblib.load('scaler.pkl')
    
    # Ensure input is a DataFrame with correct column names
    if isinstance(input_data, pd.DataFrame):
        # DataFrame already has correct column names
        input_df = input_data.copy()
    elif isinstance(input_data, (list, np.ndarray)):
        # Convert list/array to DataFrame with correct column names
        input_df = pd.DataFrame([input_data] if len(np.array(input_data).shape) == 1 else input_data, 
                               columns=FEATURE_NAMES)
    else:
        raise ValueError("Input must be a DataFrame, list, or numpy array")
    
    # Scale input - DataFrame is preserved through transform
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    
    return prediction


if __name__ == "__main__":
    # Test the function
    example_input = [3, 1, 3, 4, 2]
    try:
        stress_level = predict_stress_level(example_input)
        print(f"Predicted Stress Level: {stress_level}")
    except Exception as e:
        print(f"Error: {e}")