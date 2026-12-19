from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.title("Titanic survival")
model_path = Path(__file__).with_name("survival-comparison.joblib")
if not model_path.exists():
    st.info("Run survival-comparison.ipynb in this folder to create the model, then refresh.")
    st.stop()

model = joblib.load(model_path)

st.caption("Random forest with five passenger features")
left, right = st.columns(2)
with left:
    pclass = st.selectbox("Passenger class", [1, 2, 3])
    sex = st.selectbox("Sex", ["Male", "Female"])
    age = st.slider("Age", 0.0, 80.0, 25.0, step=0.5)
with right:
    fare = st.number_input("Ticket fare", 0.0, 513.0, 50.0)
    port = st.selectbox("Port of embarkation", ["Southampton", "Cherbourg", "Queenstown"])

features = {
    "pclass": pclass,
    "sex": int(sex == "Female"),
    "age": age,
    "fare": fare,
    "embarked": {"Cherbourg": 0, "Queenstown": 1, "Southampton": 2}[port],
}

if st.button("Predict survival"):
    result = model.predict(pd.DataFrame([features]))[0]
    st.metric("Predicted outcome", result)
