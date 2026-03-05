import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

class TrafficSTGCN(nn.Module):
    def __init__(self, num_nodes, input_dim, hidden_dim, output_dim, horizon):
        super(TrafficSTGCN, self). __init__()
        self.num_nodes = num_nodes
        self.horizon = horizon
        
        # Spatial Layer (GCN)
        self.gcn = GCNConv(input_dim, hidden_dim)
        
        # Temporal Layer (LSTM)
        # Input to LSTM will be (batch, window, hidden_dim * num_nodes)
        self.lstm = nn.LSTM(hidden_dim * num_nodes, hidden_dim * num_nodes, batch_first=True)
        
        # Final Output Layer
        self.fc = nn.Linear(hidden_dim * num_nodes, num_nodes * horizon)

    def forward(self, x, edge_index):
        # x shape: [batch, window_size, num_nodes]
        batch_size, window_size, num_nodes = x.size()
        
        # 1. Spatial Processing
        # We need to process each time step and each batch through the GCN
        # Reshape to [batch * window_size * num_nodes, 1]
        x_gcn = x.view(-1, 1) 
        
        # Create a giant batch of graphs for parallel processing
        # For simplicity in this scratch version, we process per time-step
        spatial_features = []
        for t in range(window_size):
            # snapshot shape: [batch, num_nodes]
            snapshot = x[:, t, :].reshape(-1, 1) 
            # Note: For a real large-scale framework, we'd use Batching from PyG
            h = torch.relu(self.gcn(snapshot, edge_index))
            spatial_features.append(h.view(batch_size, 1, -1))
        
        # 2. Temporal Processing
        x_st = torch.cat(spatial_features, dim=1) # [batch, window, num_nodes * hidden]
        x_st, _ = self.lstm(x_st)
        
        # 3. Prediction
        out = self.fc(x_st[:, -1, :]) # Take last time step
        return out.view(batch_size, self.horizon, num_nodes)