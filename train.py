import torch
import torch.nn as nn
import os
import numpy as np
from src.data_loader import prepare_data_loaders, get_real_adjacency_matrix
from src.models.traffic_lstm import TrafficLSTM # Make sure to save the LSTM model first
from src.utils import calculate_metrics

# Hyperparameters
BATCH_SIZE = 16 
EPOCHS = 20
HIDDEN = 64

def main():
    os.makedirs('models', exist_ok=True)

    # 1. Load Data
    # window=12 (1 hour of history), horizon=12 (predict 1 hour ahead)
    train_loader, test_loader, sensor_ids = prepare_data_loaders(
        'data/raw/metr_la.csv', batch_size=BATCH_SIZE
    )
    
    num_sensors = len(sensor_ids)

    # 2. Model & Optimizer (Using LSTM)
    model = TrafficLSTM(num_nodes=num_sensors, input_dim=1, hidden_dim=HIDDEN, 
                         output_dim=1, horizon=12)
    
    # Using CPU for maximum stability with large sensor counts
    device = torch.device("cpu")
    model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    print(f"Starting LSTM Training: 207 sensors | Metrics: MAE, RMSE, R²")

    for epoch in range(EPOCHS):
        model.train()
        epoch_losses = []
        epoch_maes = []
        epoch_r2s = []
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            # Forward
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            # Metrics calculation
            mae, rmse, r2 = calculate_metrics(batch_y, outputs)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            epoch_losses.append(loss.item())
            epoch_maes.append(mae)
            epoch_r2s.append(r2)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}]")
        print(f" >> Loss: {np.mean(epoch_losses):.4f} | MAE: {np.mean(epoch_maes):.4f} | R²: {np.mean(epoch_r2s):.4f}")

    # Save the trained brain
    torch.save(model.state_dict(), 'models/traffic_lstm_prod.pt')
    print("Training Complete! Ready for Real-Time Deployment.")

if __name__ == "__main__":
    main()