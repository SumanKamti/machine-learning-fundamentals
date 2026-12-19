from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.title("Afternoon humidity")
model_path = Path(__file__).with_name("humidity.joblib")
if not model_path.exists():
    st.info("Run humidity.ipynb in this folder to create the model, then refresh.")
    st.stop()

model = joblib.load(model_path)

st.write("Enter the 9 am weather readings to estimate relative humidity at 3 pm.")
left, right = st.columns(2)
with left:
    pressure = st.number_input("Air pressure", value=918.92)
    temperature = st.number_input("Air temperature", value=65.72)
    direction = st.number_input("Average wind direction", 0.0, 360.0, 166.0)
    speed = st.number_input("Average wind speed", min_value=0.0, value=3.87)
    humidity = st.slider("Relative humidity (%)", 0.0, 100.0, 23.2)
with right:
    gust_direction = st.number_input("Gust direction", 0.0, 360.0, 177.3)
    gust_speed = st.number_input("Maximum wind speed", min_value=0.0, value=4.94)
    rain = st.number_input("Rain accumulation", min_value=0.0)
    duration = st.number_input("Rain duration", min_value=0.0)

if st.button("Estimate humidity"):
    inputs = pd.DataFrame([{
        "air_pressure_9am": pressure,
        "air_temp_9am": temperature,
        "avg_wind_direction_9am": direction,
        "avg_wind_speed_9am": speed,
        "max_wind_direction_9am": gust_direction,
        "max_wind_speed_9am": gust_speed,
        "rain_accumulation_9am": rain,
        "rain_duration_9am": duration,
        "relative_humidity_9am": humidity,
    }])
    st.metric("Relative humidity at 3 pm", f"{model.predict(inputs)[0]:.1f}%")
