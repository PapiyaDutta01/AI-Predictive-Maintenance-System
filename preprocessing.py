import pandas as pd

# Load Dataset
data = pd.read_csv(
    "dataset/predictive_maintenance_100_samples.csv"
)

# Dataset Information
print(data.info())

# Missing Values
print(data.isnull().sum())

# Remove Missing Values
data.dropna(inplace=True)

# Remove Duplicates
data.drop_duplicates(inplace=True)

# Statistical Summary
print(data.describe())

# Feature Selection
X = data[['Temperature',
          'Vibration',
          'Pressure',
          'RPM']]

y = data['Failure']

print(X.shape)
print(y.shape)

# Save Clean Dataset
data.to_csv(
    "dataset/cleaned_data.csv",
    index=False
)

print("Preprocessing Completed Successfully")