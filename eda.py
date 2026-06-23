import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("dataset/cleaned_data.csv")

print(data.describe())

# Histograms
data.hist(figsize=(10,8))
plt.show()

# Failure Distribution
data['Failure'].value_counts().plot(kind='bar')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(data.corr(),
            annot=True,
            cmap='coolwarm')
plt.show()

# Pair Plot
sns.pairplot(data,hue='Failure')
plt.show()

# Average Values
print(data.groupby('Failure').mean())