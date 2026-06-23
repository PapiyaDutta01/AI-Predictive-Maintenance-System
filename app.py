import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Predictive Maintenance",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL AND DATASET
# --------------------------------------------------

model = joblib.load("predictive_model.pkl")

data = pd.read_csv("dataset/cleaned_data.csv")

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🔧 AI-Powered Predictive Maintenance System")

st.markdown(
    """
    Industry 4.0 Predictive Maintenance Dashboard
    
    Enter machine sensor values and predict machine health.
    """
)

# --------------------------------------------------
# SIDEBAR INPUTS
# --------------------------------------------------

st.sidebar.header("Machine Sensor Inputs")

temperature = st.sidebar.number_input(
    "Temperature (°C)",
    min_value=0.0,
    value=70.0
)

vibration = st.sidebar.number_input(
    "Vibration",
    min_value=0.0,
    value=0.30
)

pressure = st.sidebar.number_input(
    "Pressure",
    min_value=0.0,
    value=4.50
)

rpm = st.sidebar.number_input(
    "RPM",
    min_value=0,
    value=1500
)

# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs(
    [
        "Prediction",
        "Real-Time Analysis",
        "EDA & Insights"
    ]
)

# ==================================================
# TAB 1 : PREDICTION
# ==================================================

with tab1:

    st.subheader("Machine Health Prediction")

    if st.button("Predict Machine Health"):

        input_data = pd.DataFrame(
            [[temperature,
              vibration,
              pressure,
              rpm]],
            columns=[
                'Temperature',
                'Vibration',
                'Pressure',
                'RPM'
            ]
        )

        prediction = model.predict(input_data)

        probability = model.predict_proba(input_data)

        failure_prob = probability[0][1] * 100

        healthy_prob = probability[0][0] * 100

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Healthy Probability",
                f"{healthy_prob:.2f}%"
            )

        with col2:
            st.metric(
                "Failure Probability",
                f"{failure_prob:.2f}%"
            )

        if prediction[0] == 0:

            st.success(
                "✅ Machine is Healthy"
            )

        else:

            st.error(
                "❌ Maintenance Required"
            )

            st.warning(
                """
                Recommended Actions:
                
                • Inspect Bearings
                
                • Check Motor Temperature
                
                • Verify Pressure Levels
                
                • Schedule Maintenance
                """
            )

# ==================================================
# TAB 2 : REAL TIME ANALYSIS
# ==================================================

with tab2:

    st.subheader("Real-Time Sensor Analysis")

    sensor_data = pd.DataFrame(
        {
            'Parameter': [
                'Temperature',
                'Vibration',
                'Pressure',
                'RPM'
            ],

            'Value': [
                temperature,
                vibration,
                pressure,
                rpm
            ]
        }
    )

    st.write("Current Sensor Readings")

    st.dataframe(sensor_data)

    st.subheader("Line Chart")

    st.line_chart(
        sensor_data.set_index('Parameter')
    )

    st.subheader("Bar Chart")

    st.bar_chart(
        sensor_data.set_index('Parameter')
    )

    st.subheader("Machine Sensor Distribution")

    fig, ax = plt.subplots()

    ax.pie(
        sensor_data["Value"],
        labels=sensor_data["Parameter"],
        autopct="%1.1f%%"
    )

    st.pyplot(fig)

# ==================================================
# TAB 3 : EDA & INSIGHTS
# ==================================================

with tab3:

    st.subheader("Exploratory Data Analysis")

    # --------------------------------------------
    # HISTOGRAM
    # --------------------------------------------

    st.markdown("### Temperature Distribution")

    fig, ax = plt.subplots()

    ax.hist(
        data['Temperature'],
        bins=10
    )

    ax.set_xlabel("Temperature")

    ax.set_ylabel("Frequency")

    st.pyplot(fig)

    # --------------------------------------------
    # SCATTER PLOT
    # --------------------------------------------

    st.markdown(
        "### Temperature vs Vibration"
    )

    fig, ax = plt.subplots()

    ax.scatter(
        data['Temperature'],
        data['Vibration']
    )

    ax.set_xlabel("Temperature")

    ax.set_ylabel("Vibration")

    st.pyplot(fig)

    # --------------------------------------------
    # BOX PLOT
    # --------------------------------------------

    st.markdown("### Temperature Box Plot")

    fig, ax = plt.subplots()

    sns.boxplot(
        y=data['Temperature'],
        ax=ax
    )

    st.pyplot(fig)

    # --------------------------------------------
    # CORRELATION HEATMAP
    # --------------------------------------------

    st.markdown("### Correlation Heatmap")

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    sns.heatmap(
        data.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    # --------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------

    st.markdown(
        "### Feature Importance"
    )

    importance = model.feature_importances_

    importance_df = pd.DataFrame(
        {
            'Feature': [
                'Temperature',
                'Vibration',
                'Pressure',
                'RPM'
            ],

            'Importance': importance
        }
    )

    st.bar_chart(
        importance_df.set_index(
            'Feature'
        )
    )

    st.dataframe(
        importance_df
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "Developed for Industry 4.0 Predictive Maintenance using Machine Learning and Streamlit."
)