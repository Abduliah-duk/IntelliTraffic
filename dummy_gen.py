import pandas as pd
import numpy as np
data = np.random.normal(50, 15, size=(1000, 10)) 
pd.DataFrame(data).to_csv('data/traffic_sample.csv', index=False)