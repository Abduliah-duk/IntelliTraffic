import torch
import torch.nn as nn

class TrafficLSTM(nn.Module):
    def __init__(self, num_nodes, input_dim=1, hidden_dim=64, output_dim=1, horizon=12):
        super().__init__()
        self.num_nodes = num_nodes
        self.horizon = horizon
        
        # LSTM processes (Batch, Time, Features)
        # We treat all sensors as features: input_dim * num_nodes
        self.lstm = nn.LSTM(input_dim * num_nodes, hidden_dim, batch_first=True)
        self.regressor = nn.Linear(hidden_dim, output_dim * num_nodes * horizon)

    def forward(self, x):
        batch_size = x.size(0)
        # Flatten sensors into feature vector: [Batch, Window, Nodes*Features]
        x = x.view(batch_size, x.size(1), -1)
        
        _, (hn, _) = self.lstm(x) 
        # Use last hidden state to predict future horizon
        out = self.regressor(hn[-1]) 
        
        # Reshape to [Batch, Horizon, Nodes]
        return out.view(batch_size, self.horizon, self.num_nodes)