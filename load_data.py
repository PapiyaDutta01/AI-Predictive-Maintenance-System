import pandas as pd

data = pd.read_csv("dataset/predictive_maintenance_100_samples.csv")

print("First 5 Rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns)