from fastapi import FastAPI, HTTPException
import torch
import numpy as np
from src.models.traffic_lstm import TrafficLSTM
import os
from typing import List

app = FastAPI(title="IntelliTraffic Real-Time Engine")

# --- Configuration ---
MODEL_PATH = "models/traffic_lstm_prod.pt"
NUM_SENSORS = 207
HIDDEN_DIM = 64
HORIZON = 12

# Standard METR-LA scaling values (Mean ~54, Std ~20)
# Update these if your train.py logs show different values
MEAN = 53.7 
STD = 20.2

device = torch.device("cpu")
model = None

@app.on_event("startup")
def load_assets():
    global model
    model = TrafficLSTM(num_nodes=NUM_SENSORS, hidden_dim=HIDDEN_DIM, horizon=HORIZON)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        print(f"Successfully loaded LSTM model from {MODEL_PATH}")
    else:
        print("Warning: Model file not found. Please run train.py first.")

@app.get("/")
def health_check():
    return {
        "status": "Online",
        "engine": "LSTM",
        "sensors_monitored": NUM_SENSORS,
        "prediction_horizon": "60 Minutes"
    }

@app.post("/predict/{sensor_id}")
async def predict_traffic(sensor_id: int, input_data: List[float]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(input_data) != 12:
        raise HTTPException(status_code=400, detail="Must provide exactly 12 history points.")

    try:
        # 1. Prepare Tensor: [Batch=1, Timesteps=12, Sensors=207]
        full_input = torch.zeros((1, 12, NUM_SENSORS))
        
        # Normalize the input using the same scale the model was trained on
        normalized_input = [(x - MEAN) / STD for x in input_data]
        full_input[0, :, sensor_id] = torch.tensor(normalized_input)

        # 2. Model Inference
        with torch.no_grad():
            prediction = model(full_input) # Output shape: [1, 12, 207]
            
        # 3. Extract and Inverse Transform (Normalized -> MPH)
        sensor_pred_norm = prediction[0, :, sensor_id].numpy()
        real_speeds = (sensor_pred_norm * STD) + MEAN
        
        return {
            "sensor": sensor_id,
            "forecast": {
                "short_term_15min": real_speeds[:3].tolist(),
                "long_term_60min": real_speeds.tolist(),
                "average_expected_speed": round(float(np.mean(real_speeds)), 2)
            },
            "unit": "MPH"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))