import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

# Find the main project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Find the model folder
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Load the trained LSTM model
model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "lstm_model.keras")
)

# Load the previously fitted scaler
scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)

# Load the sensor column names
with open(
    os.path.join(MODEL_DIR, "sensor_columns.json"),
    "r"
) as file:
    sensor_columns = json.load(file)



def predict_rul(engine_data):

    # Sort the engine data by cycle
    engine_data = engine_data.sort_values("cycle")

    # Check whether we have at least 50 cycles
    if len(engine_data) < 50:
        raise ValueError("At least 50 cycles are required.")

    # Select the latest 50 cycles
    latest_50 = engine_data.tail(50)

    # Select the 15 sensor columns
    sensor_data = latest_50[sensor_columns]

    # Scale the sensor values
    scaled_data = scaler.transform(sensor_data)

    # Reshape data for the LSTM
    input_data = np.reshape(scaled_data, (1, 50, 15))

    # Predict RUL
    prediction = model.predict(input_data, verbose=0)

    # Extract the prediction
    predicted_rul = float(prediction[0][0])

    return predicted_rul