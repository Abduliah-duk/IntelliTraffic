import torch
import matplotlib.pyplot as plt
import numpy as np
from src.data_loader import TrafficDataset, get_mock_edge_index
from src.models.stgcn import TrafficSTGCN

def visualize_results():
    # 1. Load Data
    dataset = TrafficDataset('data/traffic_sample.csv', window_size=12, horizon=3)
    X, y = dataset.generate_sequences()
    num_sensors = X.shape[2]
    
    # 2. Setup Model (Match training params)
    model = TrafficSTGCN(num_nodes=num_sensors, input_dim=1, hidden_dim=16, 
                         output_dim=1, horizon=3)
    
    # Use CPU/MPS for inference
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # 3. Predict
    with torch.no_grad():
        edge_index = get_mock_edge_index(num_sensors).to(device)
        preds = model(X.to(device), edge_index)

    # 4. Plot Sensor 0
    # Move back to CPU for plotting
    actual = y.cpu().numpy()
    predicted = preds.cpu().numpy()

    plt.figure(figsize=(10, 5))
    plt.plot(actual[:100, 0, 0], label='Ground Truth (Sensor 0)', color='blue', alpha=0.6)
    plt.plot(predicted[:100, 0, 0], label='ST-GCN Prediction', color='red', linestyle='--')
    plt.title('ST-GCN Traffic Flow: Predicted vs. Actual')
    plt.xlabel('Time (Sample Index)')
    plt.ylabel('Normalized Traffic Volume')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    visualize_results()