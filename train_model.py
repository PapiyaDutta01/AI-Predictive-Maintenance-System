import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Load Data
data = pd.read_csv(
    "dataset/cleaned_data.csv"
)

# Features
X = data[
    ['Temperature',
     'Vibration',
     'Pressure',
     'RPM']
]

# Target
y = data['Failure']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train
model.fit(
    X_train,
    y_train
)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(
    y_test,
    y_pred
)

print("Accuracy:", accuracy)

# Confusion Matrix
print(confusion_matrix(
    y_test,
    y_pred
))

# Classification Report
print(classification_report(
    y_test,
    y_pred
))

# Save Model
joblib.dump(
    model,
    "predictive_model.pkl"
)

print("Model Saved Successfully")