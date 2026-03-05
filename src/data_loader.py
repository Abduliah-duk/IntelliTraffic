import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

# 1. THE CLASS (Must come first)
class TrafficDataset:
    def __init__(self, data_path, window_size=12, horizon=12):
        self.window_size = window_size
        self.horizon = horizon
        
        # Load METR-LA data
        df = pl.read_csv(data_path)
        # Store sensor IDs (columns excluding the time index)
        self.sensor_ids = df.columns[1:] 
        
        # Convert to numpy and scale
        self.raw_data = df.select(self.sensor_ids).to_numpy()
        self.scaler = StandardScaler()
        self.scaled_data = self.scaler.fit_transform(self.raw_data)

    def generate_sequences(self):
        X, y = [], []
        for i in range(len(self.scaled_data) - self.window_size - self.horizon):
            X.append(self.scaled_data[i : i + self.window_size])
            y.append(self.scaled_data[i + self.window_size : i + self.window_size + self.horizon])
        
        return torch.tensor(np.array(X), dtype=torch.float32), \
               torch.tensor(np.array(y), dtype=torch.float32)

# 2. THE WRAPPER FOR BATCHING
class METRLADataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 3. HELPER FUNCTIONS
def get_real_adjacency_matrix(distance_df_path, sensor_ids, sigma=10, epsilon=0.5):
    df = pl.read_csv(distance_df_path)
    num_sensors = len(sensor_ids)
    dist_mx = np.zeros((num_sensors, num_sensors)) + np.inf
    sensor_to_idx = {str(s_id): i for i, s_id in enumerate(sensor_ids)}
    
    for row in df.rows():
        from_id, to_id, cost = str(row[0]), str(row[1]), float(row[2])
        if from_id in sensor_to_idx and to_id in sensor_to_idx:
            dist_mx[sensor_to_idx[from_id], sensor_to_idx[to_id]] = cost
            
    adj_mx = np.exp(-np.square(dist_mx / sigma))
    adj_mx[adj_mx < epsilon] = 0
    edges = np.where(adj_mx > 0)
    return torch.tensor(np.array(edges), dtype=torch.long)

def prepare_data_loaders(data_path, window=12, horizon=12, batch_size=32):
    # Now TrafficDataset is defined above, so this works!
    dataset_gen = TrafficDataset(data_path, window, horizon)
    X, y = dataset_gen.generate_sequences()
    
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    train_loader = DataLoader(METRLADataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(METRLADataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, dataset_gen.sensor_ids