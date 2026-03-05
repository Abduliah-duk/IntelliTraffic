import pandas as pd
import numpy as np

# Create 1000 time steps for 10 traffic sensors
data = np.random.normal(50, 15, size=(1000, 10)) 
df = pd.DataFrame(data, columns=[f'Sensor_{i}' for i in range(10)])
df.to_csv('IntelliTraffic/data/traffic_sample.csv', index=False)
print("Dummy data created in IntelliTraffic/data/")