import numpy as np
import os

# Create directory
os.makedirs('data/raw', exist_ok=True)

# Generate 207 sensors and 10,000 rows of traffic speeds
num_sensors = 207
num_rows = 10000
sensors = [f'sensor_{i}' for i in range(num_sensors)]

# Create random traffic data
data = np.random.normal(55, 15, size=(num_rows, num_sensors))

# Use a standard CSV write to avoid library issues
with open('data/raw/metr_la.csv', 'w') as f:
    f.write("," + ",".join(sensors) + "\n") # Header
    for i, row in enumerate(data):
        f.write(f"{i}," + ",".join(map(str, row)) + "\n")

# Create a simple distance file
with open('data/raw/distances.csv', 'w') as f:
    f.write("from,to,cost\n")
    for i in range(num_sensors - 1):
        f.write(f"{i},{i+1},{round(np.random.uniform(1, 5), 2)}\n")

print("--- SUCCESS ---")
print(f"Created data/raw/metr_la.csv ({num_rows} rows)")
print(f"Created data/raw/distances.csv")