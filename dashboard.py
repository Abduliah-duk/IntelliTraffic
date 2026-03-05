import streamlit as st
import requests
import pandas as pd

# 1. Project Identification
st.set_page_config(page_title="IntelliTraffic AI", layout="wide")
st.title("🚦 IntelliTraffic Dashboard")
st.write("Real-Time Forecasting for Project UID 24MCC20080")

# 2. User Inputs
sensor_id = st.sidebar.number_input("Sensor ID", 0, 206, 5)
history_input = st.sidebar.text_input("Last 12 Speeds (Comma Separated)", "60,55,50,45,40,35,30,25,28,32,40,45")

# 3. Prediction Logic
if st.button("Predict 60-Minute Trend"):
    try:
        # Convert text input to list of floats
        history_list = [float(x.strip()) for x in history_input.split(",")]
        
        # Call the FastAPI backend on your Mac
        response = requests.post(f"http://127.0.0.1:8000/predict/{sensor_id}", json=history_list)
        
        if response.status_code == 200:
            result = response.json()
            forecast_data = result['forecast']['long_term_60min']
            avg_speed = result['forecast']['average_expected_speed']
            
            # Display Metrics and Graph
            st.metric("Avg Predicted Speed", f"{avg_speed} MPH")
            st.line_chart(forecast_data)
            
            # --- DOWNLOAD REPORT LOGIC ---
            # Create a DataFrame for the thesis appendix
            report_df = pd.DataFrame({
                "Time_Offset_Min": [i*5 for i in range(1, 13)],
                "Predicted_Speed_MPH": forecast_data
            })

            # Prepare the CSV file
            csv = report_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📩 Download Prediction Report",
                data=csv,
                file_name=f"IntelliTraffic_Sensor_{sensor_id}_Report.csv",
                mime="text/csv",
            )
            st.success("Forecast generated! You can now download the CSV for your records.")
            
        else:
            st.error(f"Backend Error: {response.text}. Is your FastAPI (app.py) running?")
            
    except Exception as e:
        st.error(f"Error: {e}")