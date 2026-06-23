# AI-Powered Predictive Maintenance System for Industry 4.0

## Project Overview

This project uses Artificial Intelligence and Machine Learning to predict machine failures before they occur. The system analyzes sensor data such as Temperature, Vibration, Pressure, and RPM to determine machine health and generate maintenance alerts.

## Objectives

* Predict machine failures using Machine Learning
* Reduce unexpected equipment downtime
* Improve maintenance planning
* Support Industry 4.0 smart manufacturing

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Streamlit
* Joblib

## Project Structure

AI_Predictive_Maintenance/

├── dataset/

│   ├── predictive_maintenance_100_samples.csv

│   └── cleaned_data.csv

├── load_data.py

├── preprocessing.py

├── eda.py

├── train_model.py

├── predictive_model.pkl

├── app.py

├── requirements.txt

└── README.md

## Dataset Features

* Temperature
* Vibration
* Pressure
* RPM
* Failure

Failure:

* 0 = Healthy Machine
* 1 = Machine Failure

## Project Phases

### Phase 1

Requirement Analysis

### Phase 2

Software Installation and Setup

### Phase 3

Dataset Collection

### Phase 4

Data Preprocessing

### Phase 5

Exploratory Data Analysis

### Phase 6

Machine Learning Model Development

### Phase 7

Dashboard Development using Streamlit

## Machine Learning Model

Algorithm Used:

* Random Forest Classifier

Performance Metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

## Running the Project

### Install Required Libraries

pip install -r requirements.txt

### Train the Model

python train_model.py

### Run the Dashboard

python -m streamlit run app.py

## Expected Output

The dashboard allows users to:

* Enter sensor values
* Predict machine health
* Receive maintenance alerts
* Monitor machine condition

## Future Enhancements

* Real-time IoT sensor integration
* Cloud deployment
* Digital Twin implementation
* Remaining Useful Life (RUL) prediction
* Deep Learning models
* Email and SMS alerts

## Conclusion

The AI-Powered Predictive Maintenance System helps industries predict equipment failures in advance, improving reliability, reducing downtime, and supporting smart manufacturing under Industry 4.0.
