# app/predict.py
import os
import joblib
import numpy as np

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
model = joblib.load(MODEL_PATH)

# Iris species names
SPECIES_NAMES = ["setosa", "versicolor", "virginica"]

def predict(features):
    """
    Predict the Iris species based on input features.
    
    Args:
        features (list or array): List of 4 features [sepal_length, sepal_width, petal_length, petal_width]
    
    Returns:
        str: Predicted species name
    """
    # Ensure features is a 2D array for prediction
    features_array = np.array(features).reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(features_array)
    
    # Return species name
    return SPECIES_NAMES[prediction[0]]

def predict_proba(features):
    """
    Get prediction probabilities for all classes.
    
    Args:
        features (list or array): List of 4 features [sepal_length, sepal_width, petal_length, petal_width]
    
    Returns:
        dict: Dictionary mapping species names to probabilities
    """
    features_array = np.array(features).reshape(1, -1)
    probabilities = model.predict_proba(features_array)[0]
    
    return {species: float(prob) for species, prob in zip(SPECIES_NAMES, probabilities)}